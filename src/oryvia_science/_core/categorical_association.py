"""Explicit 2 x 2 categorical inference with fixed, documented table orientation.

This module consumes counts, never converts continuous phenotypes into classes.
It does not alter candidate rankings or fit adjusted genotype association models.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import barnard_exact, binomtest, boschloo_exact, fisher_exact
from scipy.stats.contingency import odds_ratio

SCHEMA = 'oryvia.categorical_association.v1'
PAYLOAD_KEYS = {'counts', 'group_labels', 'outcome_labels'}
CONFIG_KEYS = {'design', 'methods', 'sampling_design', 'confidence_level',
               'optimization_points', 'pooled'}
LIMITS = {'max_total': 20000, 'max_unconditional_total': 400,
          'optimization_points': [32, 64, 128], 'max_label_characters': 120}
FORMULAS = [{'id': 'categorical.table',
  'latex': 'T=\\begin{pmatrix}a&b\\\\c&d\\end{pmatrix},\\ n_1=a+b,\\ n_2=c+d,\\ N=n_1+n_2',
  'meaning': 'Independent groups: rows are Group A and Group B; columns are Event and Other.',
  'symbols': {'T,a,b,c,d': 'Nonnegative integer 2 by 2 count table; independent design rows are Group A/B and '
                           'columns Event/Other: a=A-event, b=A-other, c=B-event, d=B-other.',
              'n_1,n_2,N': 'Independent group sample sizes and total original observations; both row totals must be '
                           'positive.',
              'm_1,m_2': 'Column totals a+c and b+d, used in fixed-margin or independence calculations.',
              'paired_orientation': 'For paired design the same cell positions instead count A-event/B-event, '
                                    'A-event/B-other, A-other/B-event, A-other/B-other; N then counts pairs, not 2N '
                                    'independent measurements.'},
  'units': 'All cells and totals are counts; group labels and event coding determine the direction of all displayed '
           'proportions and odds ratios.',
  'assumptions': ['Input is an original count table, not a generated dichotomization of a continuous phenotype.',
                  'Independent and paired sampling designs are explicit and use different tests; aggregate counts '
                  'cannot verify the original matching or subject independence.',
                  'No covariate, kinship or genome-wide multiple-testing correction is inferred from a 2 by 2 '
                  'table.'],
  'reference_urls': ['https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.fisher_exact.html',
                     'https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html']},
 {'id': 'categorical.fisher',
  'latex': 'h(x)=\\frac{\\binom{a+c}{x}\\binom{b+d}{n_1-x}}{\\binom{N}{n_1}},\\quad p_{\\mathrm '
           'F}=\\sum_{x:h(x)\\leq h(a)}h(x)',
  'meaning': 'Two-sided Fisher probability-ordering test, conditional on both observed margins.',
  'symbols': {'X,x,a': 'Random top-left event count under fixed margins, its admissible value and the observed '
                       'top-left count.',
              'h(x)': 'Central hypergeometric probability with support max(0,n_1-(b+d))<=x<=min(n_1,a+c).',
              'n_1,N,a+c,b+d': 'Fixed Group A size, total observations, total Event count and total Other count.',
              'p_F': 'Two-sided probability-ordering tail: sum of support probabilities no larger than that of the '
                     'observed table; not generally twice the smaller one-sided tail.',
              'reported_statistic': 'SciPy Fisher statistic is the sample cross-product odds ratio ad/(bc), distinct '
                                    'from the separately reported conditional-MLE odds ratio.'},
  'units': 'Counts, odds ratios and probabilities are dimensionless; zero/infinite/undefined odds are represented '
           'with explicit statuses.',
  'assumptions': ['Conditional independence null with fixed observed margins and odds ratio one.',
                  'Probability ordering is a discrete two-sided convention; the central exact conditional interval '
                  'uses a different convention and is not its matching inversion.',
                  'Degenerate column margins produce no event variation and are labeled explicitly; zero-cell '
                  'pseudocounts are not added.'],
  'reference_urls': ['https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.fisher_exact.html',
                     'https://doi.org/10.32614/RJ-2010-008']},
 {'id': 'categorical.conditional_or',
  'latex': '\\theta=\\frac{p_1/(1-p_1)}{p_2/(1-p_2)},\\quad '
           'h_{\\theta}(x)\\propto\\binom{a+c}{x}\\binom{b+d}{n_1-x}\\theta^x,\\quad E_{\\hat\\theta}[X]=a',
  'meaning': 'Conditional maximum-likelihood odds ratio. At support boundaries the estimate can be zero or infinite.',
  'symbols': {'p_1,p_2,theta': 'Group-specific event probabilities and the A/B event-odds ratio, not a risk ratio or '
                               'causal effect.',
              'h_theta(x)': 'Fisher noncentral hypergeometric family conditional on both observed margins; '
                            'normalized over admissible top-left counts.',
              'X,a': 'Random and observed top-left counts on that conditional support.',
              'theta_hat': 'Conditional MLE satisfying E_theta[X]=a for an interior observation; differs from sample '
                           'ad/(bc).',
              'support_boundaries': 'At lower/upper support limits theta_hat can be zero/infinite; a degenerate '
                                    'support can make it unidentifiable.'},
  'units': 'Odds ratios and conditional probabilities are dimensionless; their interpretation depends on the entered '
           'sampling orientation.',
  'assumptions': ['Independent-group count sampling compatible with the conditional odds-ratio model.',
                  'Group/event swaps can invert the odds ratio; labels and orientation are retained.',
                  'Conditioning on margins does not adjust for unmeasured confounding, K or selection of a favorable '
                  'table.'],
  'reference_urls': ['https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.contingency.odds_ratio.html',
                     'https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.fisher_exact.html']},
 {'id': 'categorical.exact_interval',
  'latex': 'P_{\\theta_L}(X\\geq a)=\\alpha/2,\\quad P_{\\theta_U}(X\\leq a)=\\alpha/2,\\quad\\alpha=1-C',
  'meaning': 'Central exact conditional odds-ratio interval with confidence level C; boundary limits are zero or '
             'infinity. This interval is not the inversion of the probability-ordering two-sided Fisher test.',
  'symbols': {'C,alpha': 'Declared confidence level C in (0,1), default 0.95, and total tail allocation alpha=1-C.',
              'theta_L,theta_U': 'Lower/upper bounds of the central equal-tail exact conditional odds-ratio '
                                 'interval.',
              'P_theta': 'Tail probabilities under the conditional noncentral hypergeometric family with the '
                         'observed fixed margins.',
              'X,a': 'Admissible top-left random count and observed count; bound equations use inclusive tails.',
              'boundary_limits': 'Zero/infinite limits at support boundaries are preserved with explicit statuses; '
                                 'no finite arbitrary substitute is inserted.'},
  'units': 'Interval endpoints are dimensionless odds ratios; C and alpha are probabilities.',
  'assumptions': ['This is a central conditional confidence interval, not a Bayesian credible interval.',
                  'Discreteness can make it conservative; it is not the inversion of the probability-ordering Fisher '
                  'two-sided P.',
                  'The same interval is displayed beside optional unconditional tests without claiming test-interval '
                  'equivalence.'],
  'reference_urls': ['https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.contingency.odds_ratio.html',
                     'https://doi.org/10.32614/RJ-2010-008']},
 {'id': 'categorical.description',
  'latex': '\\hat p_1=a/n_1,\\quad\\hat p_2=c/n_2,\\quad\\widehat{\\Delta p}=\\hat p_1-\\hat p_2,\\quad E_{ij}=n_i '
           'm_j/N',
  'meaning': 'Observed event proportions, their descriptive difference, and expected counts under independence. '
             'These proportions reflect the entered sampling table.',
  'symbols': {'p_hat_1,p_hat_2': 'Observed Group A/B event fractions a/n_1 and c/n_2.',
              'Delta_p_hat': 'Descriptive entered-table event-proportion difference A minus B; no risk-difference '
                             'interval is constructed here.',
              'n_i,m_j,N': 'Observed independent-table row totals, column totals and total observations.',
              'E_ij': 'Expected cell count under independence given observed margins, n_i*m_j/N; not a replacement '
                      'observed count.',
              'sampling_scope': 'Case-control or other outcome-conditioned table proportions need not estimate '
                                'population event risks.'},
  'units': 'Proportions and their difference are dimensionless, optionally expressible in percentage points. E_ij is '
           'a count.',
  'assumptions': ['Positive row totals are required and original counts remain unchanged.',
                  'Expected counts below five are reported as a description, not used to switch silently to a '
                  'chi-square approximation.',
                  'These unadjusted descriptive proportions are not causal effects or population prevalence without '
                  'a compatible sampling design.'],
  'reference_urls': ['https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.fisher_exact.html',
                     'https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.contingency.odds_ratio.html']},
 {'id': 'categorical.barnard',
  'latex': 'W=\\frac{\\hat p_1-\\hat p_2}{\\sqrt{\\hat p(1-\\hat p)(1/n_1+1/n_2)}},\\quad\\hat p=(a+c)/N,\\quad '
           'p_{\\mathrm B}=\\sup_{\\pi\\in[0,1]}P_{\\pi}(|W(X)|\\geq|W(T)|)',
  'meaning': 'Barnard test for independent binomial samples; formula shows the pooled Wald statistic. Optional '
             'unpooled variance uses p1(1-p1)/n1+p2(1-p2)/n2. Nuisance-probability maximization is numerical.',
  'symbols': {'n_1,n_2,p_hat_1,p_hat_2': 'Fixed independent binomial sample sizes and observed event proportions in '
                                         'the public row-oriented table.',
              'p_hat,W': 'Pooled event fraction and pooled Wald difference statistic; pooled=false instead uses '
                         'p1*(1-p1)/n1+p2*(1-p2)/n2 in its variance.',
              'pi': 'Common nuisance event probability under the equality null, maximized over [0,1].',
              'X,T': 'Random pair of independent binomial counts and observed table; the two-sided tail uses '
                     'absolute Wald statistics.',
              'optimization_points': 'Prespecified SciPy numerical nuisance-search points (32,64,128), not a '
                                     'significance parameter; public counts are transposed for SciPy column-sample '
                                     'orientation.'},
  'units': 'W and probabilities are dimensionless; sample sizes are counts.',
  'assumptions': ['Requires explicit independent_binomial sampling; fixed-both-margin or paired tables do not use '
                  'this unconditional test.',
                  'The mathematical nuisance supremum is evaluated numerically, with actual SciPy settings/version '
                  'retained.',
                  'The displayed central conditional odds-ratio interval is not a matching inversion of Barnard; no '
                  'across-method or genome-wide correction is added.'],
  'reference_urls': ['https://doi.org/10.1093/biomet/34.1-2.123',
                     'https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.barnard_exact.html']},
 {'id': 'categorical.boschloo',
  'latex': 'p_{\\mathrm{Bo},s}=\\sup_{\\pi\\in[0,1]}P_{\\pi}(p_{\\mathrm F,s}(X)\\leq p_{\\mathrm F,s}(T)),\\quad '
           'p_{\\mathrm{Bo},2}=\\min\\{1,2\\min(p_{\\mathrm{Bo},<},p_{\\mathrm{Bo},>})\\}',
  'meaning': 'SciPy Boschloo two-sided convention: twice the smaller one-sided unconditional P value, capped at one.',
  'symbols': {'s,p_F,s': 'One-sided direction s=less/greater and its one-sided conditional Fisher P used as a test '
                         'statistic.',
              'pi,X,T': 'Common nuisance binomial probability, random independent-sample table and observed table.',
              'p_Bo,s': 'One-sided unconditional tail probability maximized over pi in [0,1].',
              'p_Bo,2': 'SciPy two-sided convention min(1,2*min(p_less,p_greater)); not Fisher probability ordering.',
              'optimization_points': 'Prespecified numerical nuisance-search points with row-to-column transpose for '
                                     'native SciPy.'},
  'units': 'All test statistics/tail probabilities are dimensionless; the sampling table consists of counts.',
  'assumptions': ['Requires explicit independent_binomial sampling and independent groups.',
                  'Nuisance maximization is numerical; requested search settings are computation controls.',
                  'Displayed conditional odds-ratio interval and optional Fisher/Barnard outputs have their own '
                  'conventions; choosing the smallest reported P is not a new calibrated test.'],
  'reference_urls': ['https://doi.org/10.1111/j.1467-9574.1970.tb00104.x',
                     'https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.boschloo_exact.html']},
 {'id': 'categorical.mcnemar',
  'latex': 'B\\mid(b+c)\\sim\\mathrm{Binomial}(b+c,1/2),\\quad p_{\\mathrm{McN}}=\\min\\{1,2P(B\\leq\\min(b,c))\\}',
  'meaning': 'Exact McNemar test for paired binary observations. Rows are the outcomes at condition A and columns '
             'the outcomes at condition B.',
  'symbols': {'a,b,c,d': 'Paired cells: both Event, A Event/B Other, A Other/B Event, both Other.',
              'b+c,B': 'Number of discordant pairs and random A-only-event count among them under marginal '
                       'homogeneity.',
              '1/2': 'Equal discordance-direction probability under the paired null; pairs are independent while '
                     'observations within a pair are related.',
              'p_McN': 'Exact symmetric binomial two-sided probability, capped at one.',
              'no_discordance': 'If b+c=0, P=1 and the lack of discordant information is explicit; no odds estimate '
                                'is fabricated.'},
  'units': 'Discordant totals are pair counts; test P is dimensionless. N counts original pairs.',
  'assumptions': ['Genuinely matched independent pairs with binary outcomes; repeated pairs from one material need '
                  'another dependence model.',
                  'Concordant pairs do not contribute to the conditional discordance test.',
                  'The module uses exact binomial inference, not the asymptotic continuity-corrected chi-square '
                  'test.'],
  'reference_urls': ['https://doi.org/10.1007/BF02295996',
                     'https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.binomtest.html']},
 {'id': 'categorical.paired_effect',
  'latex': '\\widehat{\\Delta '
           'p}_{A-B}=(b-c)/N,\\quad\\hat\\theta_{\\mathrm{discordant}}=b/c,\\quad\\theta\\in[q_L/(1-q_L),q_U/(1-q_U)]',
  'meaning': 'Paired event-proportion difference and discordance odds ratio. qL and qU are Clopper-Pearson limits '
             'for b successes among b+c discordant pairs.',
  'symbols': {'N,b,c': 'Total original pairs, A-only Event and B-only Event discordance counts.',
              'Delta_p_A-B': 'Observed paired marginal event-proportion difference (b-c)/N.',
              'theta_hat_discordant': 'b/c, conditional direction odds among discordant pairs; not an '
                                      'independent-group odds ratio or population risk ratio.',
              'q,q_L,q_U': 'q=b/(b+c) and its central exact Clopper-Pearson binomial limits.',
              'theta_interval': 'Monotone transformation q/(1-q) of the binomial limits, with zero/infinite '
                                'endpoints retained.',
              'empty_discordance': 'When b+c=0, the discordance odds estimate is undefined and the interval spans '
                                   '[0,infinity]; no risk evidence is inferred from it.'},
  'units': 'Differences, discordance fractions and odds ratios are dimensionless. No separate interval for the '
           'paired risk difference is constructed.',
  'assumptions': ['At least one discordant pair is needed to estimate direction odds.',
                  'Pairs, rather than both members counted separately, are the independent sampling units.',
                  'Exact binomial interval interpretation is conditional on discordance; it does not establish a '
                  'causal condition effect.'],
  'reference_urls': ['https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.binomtest.html',
                     'https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html']}]
REFERENCES = [
    {'id': 'scipy_fisher', 'title': 'SciPy: fisher_exact', 'url': 'https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.fisher_exact.html'},
    {'id': 'scipy_or', 'title': 'SciPy: conditional odds_ratio and confidence_interval', 'url': 'https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.contingency.odds_ratio.html'},
    {'id': 'fay2010', 'title': 'Fay MP (2010). Two-sided Exact Tests and Matching Confidence Intervals for Discrete Data. The R Journal 2:53-58.', 'url': 'https://doi.org/10.32614/RJ-2010-008'},
    {'id': 'barnard1947', 'title': 'Barnard GA (1947). Significance tests for 2 x 2 tables. Biometrika 34:123-138.', 'url': 'https://doi.org/10.1093/biomet/34.1-2.123'},
    {'id': 'scipy_barnard', 'title': 'SciPy: barnard_exact', 'url': 'https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.barnard_exact.html'},
    {'id': 'boschloo1970', 'title': 'Boschloo RD (1970). Raised conditional level of significance for the 2 x 2-table when testing the equality of two probabilities. Statistica Neerlandica 24:1-9.', 'url': 'https://doi.org/10.1111/j.1467-9574.1970.tb00104.x'},
    {'id': 'scipy_boschloo', 'title': 'SciPy: boschloo_exact', 'url': 'https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.boschloo_exact.html'},
    {'id': 'mcnemar1947', 'title': 'McNemar Q (1947). Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika 12:153-157.', 'url': 'https://doi.org/10.1007/BF02295996'},
    {'id': 'scipy_binomial', 'title': 'SciPy: binomtest and exact proportion interval', 'url': 'https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.binomtest.html'},
    {'id': 'statsmodels_mcnemar', 'title': 'statsmodels: McNemar exact binomial test', 'url': 'https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html'},
]


def _labels(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(name + ' must contain two labels')
    if any(not isinstance(x, str) or not x.strip() or len(x) > LIMITS['max_label_characters']
           or any(ord(c) < 32 for c in x) for x in value):
        raise ValueError(name + ' must contain nonempty text without control characters (at most 120 characters each)')
    result = [x.strip() for x in value]
    if result[0] == result[1]:
        raise ValueError(name + ' must identify distinct categories')
    return result


def _validate(payload, config):
    if not isinstance(payload, dict) or set(payload) - PAYLOAD_KEYS:
        raise ValueError('Payload allows only counts, group_labels and outcome_labels')
    raw = payload.get('counts')
    if not isinstance(raw, (list, tuple)) or len(raw) != 2 or any(
            not isinstance(row, (list, tuple)) or len(row) != 2 for row in raw):
        raise ValueError('counts must be a 2 x 2 table of nonnegative integer counts')
    if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) or x < 0
           or x > LIMITS['max_total'] for row in raw for x in row):
        raise ValueError('counts must be nonnegative integers; fractional, Boolean and text counts are not accepted')
    counts = np.asarray(raw, dtype=np.int64)
    total = int(counts.sum())
    if not 0 < total <= LIMITS['max_total']:
        raise ValueError('Total count must be between 1 and 20000')
    groups = _labels(payload.get('group_labels', ['Group A', 'Group B']), 'group_labels')
    outcomes = _labels(payload.get('outcome_labels', ['Event', 'Other']), 'outcome_labels')
    if config is None:
        config = {}
    if not isinstance(config, dict) or set(config) - CONFIG_KEYS:
        raise ValueError('Unknown categorical settings; allowed: ' + ', '.join(sorted(CONFIG_KEYS)))
    cfg = dict(config)
    design = cfg.get('design', 'independent')
    if design not in ('independent', 'paired'):
        raise ValueError('design must be independent or paired')
    methods = cfg.get('methods', ['fisher'] if design == 'independent' else ['mcnemar'])
    allowed = {'fisher', 'barnard', 'boschloo'} if design == 'independent' else {'mcnemar'}
    if not isinstance(methods, list) or not methods or any(not isinstance(x, str) or x not in allowed for x in methods) or len(set(methods)) != len(methods):
        raise ValueError('Choose distinct methods compatible with the declared design: ' + ', '.join(sorted(allowed)))
    sampling = cfg.get('sampling_design', 'unspecified')
    if sampling not in ('unspecified', 'independent_binomial', 'fixed_margins'):
        raise ValueError('Unknown sampling_design')
    confidence = cfg.get('confidence_level', .95)
    if isinstance(confidence, (bool, np.bool_)) or not isinstance(confidence, Real) or not math.isfinite(float(confidence)) or not 0 < confidence < 1:
        raise ValueError('confidence_level must be a finite number strictly between zero and one')
    points = cfg.get('optimization_points', 32)
    if isinstance(points, (bool, np.bool_)) or not isinstance(points, Integral) or points not in LIMITS['optimization_points']:
        raise ValueError('optimization_points must be 32, 64 or 128')
    pooled = cfg.get('pooled', True)
    if not isinstance(pooled, bool):
        raise ValueError('pooled must be Boolean')
    unconditional = bool({'barnard', 'boschloo'} & set(methods))
    if design == 'paired':
        if set(config) & {'sampling_design', 'optimization_points', 'pooled'}:
            raise ValueError('Paired design does not use sampling_design, optimization_points or pooled')
    else:
        if np.any(counts.sum(axis=1) == 0):
            raise ValueError('Each independent group must contain at least one observation')
        if unconditional and sampling != 'independent_binomial':
            raise ValueError('Barnard and Boschloo require sampling_design=independent_binomial')
        if unconditional and total > LIMITS['max_unconditional_total']:
            raise ValueError('Unconditional exact tests allow at most 400 observations per table (numerical budget)')
        if 'optimization_points' in config and not unconditional:
            raise ValueError('optimization_points applies only to Barnard or Boschloo')
        if 'pooled' in config and 'barnard' not in methods:
            raise ValueError('pooled applies only to Barnard')
    resolved = {'design': design, 'methods': list(methods), 'confidence_level': float(confidence)}
    if design == 'independent':
        resolved['sampling_design'] = sampling
    if unconditional:
        resolved['optimization_points'] = int(points)
    if 'barnard' in methods:
        resolved['pooled'] = pooled
    return counts, groups, outcomes, resolved


def _number(value):
    value = float(value)
    if math.isnan(value):
        return {'value': None, 'status': 'not_identifiable'}
    if math.isinf(value):
        return {'value': None, 'status': 'positive_infinity' if value > 0 else 'negative_infinity'}
    return {'value': value, 'status': 'finite'}


def validate_contingency(payload, config=None):
    """Validate an API request before queueing; perform no statistical analysis."""
    _validate(payload, config)


def _interval(estimate, low, high, level, method):
    est, lo, hi = _number(estimate), _number(low), _number(high)
    return {'estimate': est['value'], 'estimate_status': est['status'],
            'ci_low': lo['value'], 'ci_low_status': lo['status'],
            'ci_high': hi['value'], 'ci_high_status': hi['status'],
            'confidence_level': level, 'interval_method': method}


def _p_record(name, pvalue, statistic, statistic_name, definition, status='complete'):
    value = _number(statistic)
    return {'method': name, 'alternative': 'two-sided', 'pvalue': float(pvalue),
            'statistic': value['value'], 'statistic_status': value['status'],
            'statistic_name': statistic_name, 'two_sided_definition': definition,
            'status': status}


def _independent(counts, groups, outcomes, cfg):
    a, b, c, d = map(int, counts.flat)
    n1, n2 = a+b, c+d
    total = n1+n2
    degenerate = a+c == 0 or b+d == 0
    rates = [a/n1, c/n2]
    expected = np.outer(counts.sum(axis=1), counts.sum(axis=0)) / total
    sample = odds_ratio(counts, kind='sample').statistic
    fitted = odds_ratio(counts, kind='conditional')
    ci = fitted.confidence_interval(confidence_level=cfg['confidence_level'], alternative='two-sided')
    effect = _interval(fitted.statistic, ci.low, ci.high, cfg['confidence_level'],
                       'central_exact_conditional')
    effect.update({'name': 'conditional_odds_ratio', 'sample_odds_ratio': _number(sample)['value'],
                   'sample_odds_ratio_status': _number(sample)['status'],
                   'direction': 'event_odds_group_A_divided_by_group_B'})
    tests = []
    for method in cfg['methods']:
        if method == 'fisher':
            fitted_test = fisher_exact(counts, alternative='two-sided')
            tests.append(_p_record('fisher', fitted_test.pvalue, fitted_test.statistic,
                                  'sample_odds_ratio', 'fixed_margin_probability_ordering',
                                  'degenerate_margin' if degenerate else 'complete'))
        elif method == 'barnard':
            # SciPy treats columns as independent samples; public rows are groups.
            fitted_test = barnard_exact(counts.T, alternative='two-sided',
                                        pooled=cfg['pooled'], n=cfg['optimization_points'])
            tests.append(_p_record('barnard', fitted_test.pvalue, fitted_test.statistic,
                                  'pooled_wald' if cfg['pooled'] else 'unpooled_wald',
                                  'absolute_wald_tail_nuisance_supremum',
                                  'degenerate_margin' if degenerate else 'complete'))
        elif method == 'boschloo':
            fitted_test = boschloo_exact(counts.T, alternative='two-sided', n=cfg['optimization_points'])
            tests.append(_p_record('boschloo', fitted_test.pvalue, fitted_test.statistic,
                                  'selected_one_sided_fisher_pvalue',
                                  'twice_smaller_one_sided_unconditional_pvalue',
                                  'degenerate_margin' if degenerate else 'complete'))
    return {
        'status': 'degenerate_margin' if degenerate else 'complete',
        'sample_unit': 'independent_observation', 'n': total, 'group_n': [n1, n2],
        'event_proportions': rates, 'event_proportion_difference_A_minus_B': rates[0]-rates[1],
        'event_proportion_difference_scope': 'descriptive_entered_table',
        'expected_counts': expected.tolist(), 'expected_count_basis': 'independence_given_margins',
        'expected_count_below_five': int((expected < 5).sum()),
        'zero_cells': [[i, j] for i in range(2) for j in range(2) if counts[i, j] == 0],
        'row_labels': groups, 'column_labels': outcomes,
        'effect': effect, 'tests': tests, 'confidence_interval_test_pairing': 'different_two_sided_conventions',
    }


def _paired(counts, groups, outcomes, cfg):
    a, b, c, d = map(int, counts.flat)
    total = a+b+c+d
    discordant = b+c
    if discordant:
        fitted = binomtest(b, discordant, p=.5, alternative='two-sided')
        ci = fitted.proportion_ci(confidence_level=cfg['confidence_level'], method='exact')
        estimate = b/c if c else math.inf
        low = ci.low/(1-ci.low) if ci.low < 1 else math.inf
        high = ci.high/(1-ci.high) if ci.high < 1 else math.inf
        pvalue = float(fitted.pvalue)
        q = b/discordant
    else:
        estimate, low, high, pvalue, q = math.nan, 0, math.inf, 1., None
    effect = _interval(estimate, low, high, cfg['confidence_level'], 'clopper_pearson_transformed_discordance')
    effect.update({'name': 'discordant_pair_odds_ratio', 'direction': 'A_event_B_other_divided_by_A_other_B_event'})
    rates = [(a+b)/total, (a+c)/total]
    tests = [_p_record('mcnemar', pvalue, min(b, c), 'smaller_discordant_count',
                        'exact_binomial_two_sided', 'no_discordant_pairs' if not discordant else 'complete')]
    return {'status': 'complete' if discordant else 'no_discordant_pairs',
            'sample_unit': 'pair', 'n': total, 'group_n': [total, total],
            'event_proportions': rates, 'event_proportion_difference_A_minus_B': (b-c)/total,
            'event_proportion_difference_scope': 'descriptive_paired_marginals',
            'expected_counts': None, 'expected_count_basis': 'not_applicable_to_marginal_homogeneity_test',
            'discordant_n': discordant, 'discordant_fraction_A_event': q,
            'expected_discordant_counts_under_null': [discordant/2, discordant/2],
            'zero_cells': [[i, j] for i in range(2) for j in range(2) if counts[i, j] == 0],
            'row_labels': [groups[0] + ': ' + x for x in outcomes],
            'column_labels': [groups[1] + ': ' + x for x in outcomes],
            'effect': effect, 'tests': tests, 'confidence_interval_test_pairing': 'exact_symmetric_binomial_null'}


def _cell_text(value):
    # Spreadsheet display escaping does not change the JSON scientific values.
    if value is None:
        return ''
    if isinstance(value, (list, dict)):
        value = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
        return "'" + value
    return value


def _export(result, outdir):
    dest = Path(outdir)
    dest.mkdir(parents=True, exist_ok=True)
    (dest/'categorical_result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    for table in result['tables']:
        rows = table['rows']
        if not rows:
            continue
        with (dest/(table['id']+'.tsv')).open('w', encoding='utf-8-sig', newline='') as stream:
            columns = list(rows[0])
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow([_cell_text(c) for c in columns])
            writer.writerows([_cell_text(row.get(c)) for c in columns] for row in rows)


def analyze_contingency(payload, config=None, outdir=None):
    """Analyze one explicit 2 x 2 table. See README for design and label meanings."""
    counts, groups, outcomes, cfg = _validate(payload, config)
    normalized = {'counts': counts.tolist(), 'group_labels': groups, 'outcome_labels': outcomes}
    analysis = (_independent if cfg['design'] == 'independent' else _paired)(counts, groups, outcomes, cfg)
    input_digest = hashlib.sha256(json.dumps({'payload': normalized, 'config': cfg}, sort_keys=True,
                                             ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    observed = [{'row': analysis['row_labels'][i], 'column': analysis['column_labels'][j],
                 'count': int(counts[i, j]),
                 'expected_count': analysis['expected_counts'][i][j] if analysis['expected_counts'] is not None else None}
                for i in range(2) for j in range(2)]
    proportions = [{'group': groups[i], 'event': outcomes[0], 'event_proportion': analysis['event_proportions'][i],
                    'n': analysis['group_n'][i]} for i in range(2)]
    summary = {'design': cfg['design'], 'status': analysis['status'], 'n': analysis['n'],
               'sample_unit': analysis['sample_unit'], 'test_n': len(analysis['tests']),
               'effect_name': analysis['effect']['name'], **analysis['effect'],
               'event_proportion_difference_A_minus_B': analysis['event_proportion_difference_A_minus_B'],
               'multiple_testing': 'not_applied_single_declared_table', 'covariate_adjustment': 'none'}
    result = {'schema': SCHEMA, 'method_id': 'categorical_association', 'status': analysis['status'],
              'input': normalized, 'config': cfg, 'summary': summary, 'analysis': analysis,
              'tables': [{'id': 'categorical_counts', 'title': 'Observed and expected counts', 'rows': observed},
                         {'id': 'categorical_tests', 'title': 'Two-sided tests', 'rows': analysis['tests']},
                         {'id': 'categorical_effect', 'title': 'Odds ratio and interval', 'rows': [analysis['effect']]},
                         {'id': 'categorical_proportions', 'title': 'Observed event proportions', 'rows': proportions}],
              'figures_data': {'counts': observed, 'event_proportions': proportions, 'odds_ratio': analysis['effect']},
              'formulas': copy.deepcopy(FORMULAS), 'references': copy.deepcopy(REFERENCES),
              'provenance': {'input_sha256': input_digest, 'implementation': 'categorical_association.py',
                             'scipy_version': scipy.__version__, 'limits': copy.deepcopy(LIMITS),
                             'continuous_phenotype_thresholding': False, 'ranking_modified': False,
                             'sampling_unit': analysis['sample_unit'], 'zero_cell_correction': None,
                             'independent_validation': False, 'historical_research_recomputed': False}}
    # Enforce a portable response before a service serializes or writes it.
    json.dumps(result, allow_nan=False)
    if outdir is not None:
        _export(result, outdir)
    return result


def example(design='independent'):
    if design == 'independent':
        return {'payload': {'counts': [[8, 2], [1, 5]], 'group_labels': ['Group A', 'Group B'],
                            'outcome_labels': ['Event', 'Other']},
                'config': {'design': 'independent', 'methods': ['fisher'], 'confidence_level': .95},
                'source': 'synthetic_explicit_counts'}
    if design == 'paired':
        return {'payload': {'counts': [[12, 5], [1, 8]], 'group_labels': ['Condition A', 'Condition B'],
                            'outcome_labels': ['Event', 'Other']},
                'config': {'design': 'paired', 'methods': ['mcnemar'], 'confidence_level': .95},
                'source': 'synthetic_explicit_counts'}
    raise ValueError('design must be independent or paired')

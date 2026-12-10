"""Two-lineage structured-coalescent forward probabilities via Laplace resolvents.

All demographic and clock rates are explicit inputs. This small time-homogeneous
model compares fixed candidates; it neither fits a domestication date nor runs MCMC.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import math
import warnings
from pathlib import Path
import numpy as np
from scipy import linalg, special

METHOD_ID = 'coalescent_laplace'
SCHEMA = 'oryvia.coalescent_laplace.v1'
PAYLOAD_KEYS = {'blocks', 'models', 'mutation_rate_per_base', 'mutation_rate_source',
                'rate_unit', 'block_source', 'assumptions', 'provenance',
                'observation_model','selection_source'}
CONFIG_KEYS = {'laplace_s', 'model_prior','sensitivity_diagnostics'}
LIMITS = {'max_blocks': 20000, 'max_models': 16, 'max_mutation_count': 10000,
          'max_callable_length': 1000000000, 'max_laplace_points': 64,
          'max_resolvent_steps': 1000000,'max_diagnostic_designs':512,
          'max_diagnostic_count_bin':1000,'max_sensitivity_steps':100000,
          'max_sensitivity_linear_solves':1200000,
          'max_sensitivity_export_bytes':32*1024*1024,'max_export_bytes':64*1024*1024}
PAIR_TYPES = ('AA', 'AB', 'BB')
RATE_KEYS = ('coal_rate_A', 'coal_rate_B', 'migration_A_to_B', 'migration_B_to_A')
ASSUMPTIONS = ('neutral_blocks_confirmed', 'within_block_recombination_negligible_confirmed',
               'infinite_sites_confirmed', 'ascertainment_accounted_confirmed',
               'independent_blocks_confirmed')
REFERENCES = [
 {'id': 'Bisschop2022', 'title': 'Bisschop G (2022). Graph-based algorithms for Laplace transformed coalescence time distributions. PLoS Computational Biology 18:e1010532.',
  'doi': '10.1371/journal.pcbi.1010532', 'url': 'https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010532',
  'supports': 'Laplace transforms of branch lengths and Poisson mutation configurations in small non-recombining blocks. This implementation uses a fixed two-lineage CTMC, not the general agemo algorithm.'},
 {'id': 'Hobolth2019', 'title': 'Hobolth A, Siri-Jegousse A, Bladt M (2019). Phase-type distributions in population genetics. Theoretical Population Biology 127:16-32.',
  'doi': '10.1016/j.tpb.2019.02.001', 'url': 'https://doi.org/10.1016/j.tpb.2019.02.001',
  'supports': 'Absorption-time distributions, matrix resolvents and moments for coalescent models. The explicit three-state specialization and finite-candidate adapter are derived here.'},
 {'id': 'AgemoDocs', 'title': 'agemo: Laplace transformed coalescence time distributions, official documentation.',
  'url': 'https://agemo.readthedocs.io/en/stable/',
  'supports': 'General joint branch-type generating functions are an external extension; this module does not invoke or bundle agemo.'},
]
_symbols = {'Q': 'Transient generator in states AA, AB, BB; migration is backward in time',
            'q': 'Absorption-rate column (c_A,0,c_B)', 'alpha': 'Initial one-hot row specified by the block pair type',
            'T': 'Time to the common ancestor', 'L': 'Total branch length 2T',
            'mu_l': 'Per-lineage mutation rate per base times callable block length',
            'k': 'Observed pairwise mutation count, including zero', 's': 'Nonnegative Laplace argument'}
_conditions = ['Two sampled haploid lineages, a constant two-deme history and almost-sure absorption.',
               'Neutral infinite-sites mutations are a Poisson process conditional on genealogy; negligible within-block recombination.',
               'The rates and clock share one time unit; callable and ascertainment definitions match the observations.']
FORMULAS = [
 {'id': 'coalescent.generator', 'latex': r'Q=\begin{pmatrix}-(c_A+2m_{AB})&2m_{AB}&0\\m_{BA}&-(m_{AB}+m_{BA})&m_{AB}\\0&2m_{BA}&-(c_B+2m_{BA})\end{pmatrix},\quad q=(c_A,0,c_B)^T',
  'meaning': 'Each of two A lineages migrates backward to B at rate m_AB; a mixed pair has one lineage eligible for each direction. Coalescence occurs only when both lineages occupy the same deme.',
  'symbols': _symbols, 'units': 'Q,q and all rates: inverse declared time unit.', 'assumptions': _conditions,
  'reference_urls': [REFERENCES[0]['url'], REFERENCES[1]['url']]},
 {'id': 'coalescent.laplace', 'latex': r'\phi_T(s)=\alpha(sI-Q)^{-1}q,\qquad \phi_L(s)=\alpha(2sI-Q)^{-1}q,\qquad E[T]=\alpha(-Q)^{-1}{\bf1}',
  'meaning': 'Integrating the transient density alpha exp(Qt) q yields the resolvent. Unreachable states are removed separately for each declared initial pair, before solving.',
  'symbols': _symbols, 'units': 's: inverse declared time; transforms: dimensionless; E[T]: declared time.',
  'assumptions': _conditions, 'reference_urls': [REFERENCES[1]['url']]},
 {'id': 'coalescent.count', 'latex': r'K_l\mid T\sim\operatorname{Poisson}(2\mu_lT),\quad P(K_l=k)=(2\mu_l)^k\alpha(2\mu_lI-Q)^{-(k+1)}q',
  'meaning': 'Integrate the Poisson count over the absorption-time density. Successive linear solves compute the matrix-power action without an explicit inverse. This specializes the branch-length generating-function principle to a pair.',
  'symbols': _symbols, 'units': 'mu_l: inverse declared time; probability: dimensionless.',
  'assumptions': _conditions, 'reference_urls': [REFERENCES[0]['url'], REFERENCES[1]['url']]},
 {'id': 'coalescent.models', 'latex': r'\ell_j=\sum_l\log P_j(K_l=k_l),\quad P(M_j\mid D)=\frac{\pi_j\exp(\ell_j)}{\sum_h\pi_h\exp(\ell_h)}',
  'meaning': 'Use the unconditional block probability for complete blocks and p_k/s_+ only for the explicitly declared K>0 sampling event. The sum is a composite working-model score when blocks are dependent or ascertainment is unresolved. Posterior model weights require all declared sampling assumptions and an explicit prior over every fixed candidate; no prior or model is learned here.',
  'symbols': {'ell_j': 'Block-count log score for candidate j', 'pi_j': 'Explicit prior probability for every supplied candidate'},
  'units': 'Log scores, prior and posterior model probabilities: dimensionless.',
  'assumptions': _conditions + ['Independent blocks and ascertainment accounted for are required for the finite-model posterior interpretation.'],
  'reference_urls': [REFERENCES[0]['url']]},
]


REFERENCES.extend([{'id': 'Rothenberg1971',
  'title': 'Identification in Parametric Models',
  'doi': '10.2307/1913267',
  'url': 'https://www.jstor.org/stable/1913267',
  'supports': 'Local and global identification are distinct, and local information/rank '
              'characterizations require regularity conditions.',
  'not_transferred': 'A floating-point finite-design Jacobian is not automatically a Fisher matrix, a '
                     'global identification theorem, a confidence interval or a proof that more complex '
                     'histories are recoverable.'},
 {'id': 'Mazet2016',
  'title': 'On the importance of being structured: instantaneous coalescence rates and human '
           'evolution—lessons for ancestral population size inference?',
  'doi': '10.1038/hdy.2015.104',
  'url': 'https://www.nature.com/articles/hdy2015104',
  'supports': 'Population structure can produce pairwise coalescence-rate patterns that a panmictic '
              'size-change model interprets misleadingly; more data alone do not repair structural '
              'misspecification.',
  'not_transferred': 'The QA prototype does not estimate an IICR curve, effective population '
                     'trajectory, bottleneck, split or domestication date.'}])
FORMULAS.extend([{'id': 'coalescent.selection',
  'latex': 'A=\\lambda I-Q,\\quad \\lambda=2\\mu l,\\quad s_+=P(K>0)=\\lambda\\alpha '
           'A^{-1}{\\bf1},\\quad p^+_k=p_k/s_+\\ (k\\ge1)',
  'meaning': 'Only a declared design that retains every block with K>0 is represented by this '
             'zero-truncated count model. Complete callable blocks retain the unconditional model. '
             'Zero-probability selection makes the candidate unavailable, never removable from its '
             'prior family.',
  'symbols': {'A': 'resolvent matrix',
              'lambda': 'two-lineage mutation rate in the callable block',
              's_+': 'probability of the exact stated selection event',
              'p_k^+': 'probability conditional on K>0'},
  'units': 'A and lambda inverse time; selection and conditional probabilities dimensionless.',
  'assumptions': ['Selection depends only on whether the observed block count is positive, with '
                  'complete detection within that event.',
                  'This does not correct a SNP chip, MAF threshold, missing callability or an unknown '
                  'discovery process.',
                  'Stable scaled solves and log probabilities avoid subtracting a P0 rounded to one.'],
  'reference_urls': ['https://doi.org/10.1016/j.tpb.2019.02.001',
                     'https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010532']},
 {'id': 'coalescent.derivative',
  'latex': 'v_0=A^{-1}q,\\quad v_k=\\lambda A^{-1}v_{k-1},\\quad w_{0j}=A^{-1}(q_j-A_jv_0),\\quad '
           'w_{kj}=A^{-1}(\\lambda_jv_{k-1}+\\lambda w_{k-1,j}-A_jv_k)',
  'meaning': 'Differentiate the finite-state resolvent action with respect to each physical demographic '
             'or mutation rate. Numerical scaling is a pointwise preconditioner; its max operation is '
             'not differentiated as a biological parameter.',
  'symbols': {'v_k': 'state vector whose initial component is P(K=k)',
              'w_kj': 'physical derivative of v_k with respect to rate theta_j',
              'q_j,A_j,lambda_j': 'derivatives of absorption column, resolvent matrix and block '
                                  'mutation rate',
              'theta_j': 'c_A,c_B,m_AB,m_BA,mu'},
  'units': 'v dimensionless; w has inverse rate units, equal to time for demographic rates and time '
           'times bases for per-base mutation rate.',
  'assumptions': ['The fixed CTMC generator and clock are differentiable in active positive rates.',
                  'A zero migration has no logarithmic parameter coordinate; an absolute one-sided '
                  'derivative may be reported separately.',
                  'An unavailable full-state boundary solve is retained as unavailable, never replaced '
                  'by zero.'],
  'reference_urls': ['https://doi.org/10.1016/j.tpb.2019.02.001',
                     'https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010532']},
 {'id': 'coalescent.score',
  'latex': '\\partial_{\\log\\theta_j}\\log p_k=\\theta_j\\frac{\\alpha w_{kj}}{\\alpha v_k},\\qquad '
           '\\partial_{\\log\\theta_j}\\log p_k^+=\\partial_{\\log\\theta_j}\\log '
           'p_k-\\partial_{\\log\\theta_j}\\log s_+',
  'meaning': 'Log-rate scores and their blockwise sum are local sensitivities of a supplied fixed '
             'candidate, not fitted parameters or a posterior interval.',
  'symbols': {'log theta_j': 'log(theta_j/theta_reference_j) in an active positive coordinate; the '
                             'derivative is independent of that fixed unit reference',
              'alpha': 'declared initial AA,AB or BB state',
              's_+': 'the exact K>0 selection probability'},
  'units': 'Log-rate scores and summed log-score gradients are dimensionless.',
  'assumptions': ['Positive rates for log coordinates and positive likelihood for the observed block.',
                  'Fixed design, model and observation law.',
                  'Block-score summation is a working composite score under dependence; no independence '
                  'is inferred from rows.'],
  'reference_urls': ['https://doi.org/10.1016/j.tpb.2019.02.001',
                     'https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010532']},
 {'id': 'coalescent.tail',
  'latex': 'P(K>K_{\\max})=\\alpha(\\lambda A^{-1})^{K_{\\max}+1}{\\bf1},\\qquad P(K>K_{\\max}\\mid '
           'K>0)=P(K>K_{\\max})/s_+',
  'meaning': 'Every displayed count design retains a final tail bin. Its probability and active '
             'derivatives use a scaled survivor recurrence, so small tails do not disappear by '
             'subtracting a rounded sum from one.',
  'symbols': {'K_max': 'explicit finite count-bin cap, a display and computational setting',
              'A,lambda,alpha,s_+': 'same resolvent, block rate, initial state and selection event as '
                                    'above'},
  'units': 'Tail probabilities and their log-rate derivatives are dimensionless.',
  'assumptions': ['Same fixed count law as the individual bins.',
                  'The count cap is not a fitted biological cutoff.',
                  'Below-range probability derivatives make the numerical rank unavailable; they are '
                  'not evidence of zero sensitivity.'],
  'reference_urls': ['https://doi.org/10.1016/j.tpb.2019.02.001',
                     'https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010532']},
 {'id': 'coalescent.local_rank',
  'latex': 'J_{rj}=\\partial_{\\log\\theta_j}P(B_r),\\quad J=U\\operatorname{diag}(\\sigma_1,\\ldots) '
           'V^T,\\quad \\widehat r=\\#\\{j:\\sigma_j>\\rho\\sigma_1\\}',
  'meaning': 'A finite probability-map Jacobian describes first-order distinguishability at this '
             'candidate and declared bin design. Thin SVD avoids allocating a count-bin by count-bin '
             'left basis.',
  'symbols': {'B_r': 'one initial-pair, callable-length and mutation-count/tail bin',
              'rho': 'relative numerical rank tolerance; default max(J dimensions) times binary64 '
                     'epsilon',
              'sigma_j': 'singular values of the probability Jacobian in active log-rate coordinates',
              'r_hat': 'floating-point diagnostic rank'},
  'units': 'The probability Jacobian, singular values and tolerance are dimensionless; changing '
           'parameter coordinates changes the geometry.',
  'assumptions': ['This is not observed or expected Fisher information.',
                  'Exact full column rank of a regular smooth finite map implies local injectivity; '
                  'numerical rank alone does not prove global identification.',
                  'Rank deficiency at one point need not prove structural non-identifiability.',
                  'No rank is assigned when a nonzero derivative is below the representable range.'],
  'reference_urls': ['https://www.jstor.org/stable/1913267']},
 {'id': 'coalescent.scale_invariance',
  'latex': 'p_k(a c_A,a c_B,a m_{AB},a m_{BA},a\\mu)=p_k(c_A,c_B,m_{AB},m_{BA},\\mu),\\quad a>0',
  'meaning': 'Common scaling leaves the count law and its K>0 conditional law unchanged. A fixed '
             'external mutation clock removes that declared free scaling direction, without adding an '
             'observation.',
  'symbols': {'a': 'positive common rate multiplier',
              'p_k': 'count probability for the same callable length and initial pair'},
  'units': 'The multiplier is dimensionless; all rates retain consistent inverse-time units.',
  'assumptions': ['The time-homogeneous fixed two-deme model is used.',
                  'The external-fixed-clock mode needs a clock source.',
                  'A fixed clock does not by itself establish uniqueness or recover a changing '
                  'population history.'],
  'reference_urls': ['https://doi.org/10.1016/j.tpb.2019.02.001',
                     'https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010532']},
 {'id': 'coalescent.label_exchange',
  'latex': 'p_k^{AB}(c_A,c_B,m_{AB},m_{BA},\\mu)=p_k^{AB}(c_B,c_A,m_{BA},m_{AB},\\mu)',
  'meaning': 'Mixed-pair-only counts have an exact A/B label-exchange ambiguity even when the local '
             'four-parameter Jacobian has full rank. Labelled AA or BB observations can distinguish '
             'that particular exchange.',
  'symbols': {'AB': 'one lineage sampled from each labelled deme',
              'A/B exchange': 'simultaneous exchange of coalescence and backward-migration labels'},
  'units': 'Both sides are dimensionless probabilities.',
  'assumptions': ['The ambiguity concerns this fixed two-deme candidate family, not all demographic '
                  'histories.',
                  'A diagnostic design containing hypothetical AA/BB rows is not actual additional '
                  'observed data.'],
  'reference_urls': ['https://doi.org/10.1016/j.tpb.2019.02.001',
                     'https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010532']}])


def _text(v, name, maximum=4000):
    if not isinstance(v, str) or not v.strip() or v != v.strip() or len(v) > maximum:
        raise ValueError(name + ' requires nonempty trimmed text')
    return v


def _number(v, name, positive=False):
    try: finite=math.isfinite(float(v)) if not isinstance(v,bool) and isinstance(v,(int,float)) else False
    except (ValueError,OverflowError):finite=False
    if not finite or v < 0 or v > 1e100 or (positive and v == 0):
        raise ValueError(name + ' must be finite ' + ('positive' if positive else 'nonnegative') + ' numeric, at most 10^100')
    return float(v)


def _integer(v, name, maximum):
    if type(v) is not int or not 0 <= v <= maximum: raise ValueError(name + ' must be a bounded nonnegative integer')
    return v


def _validate(payload, config):
    if not isinstance(payload, dict) or set(payload) - PAYLOAD_KEYS: raise ValueError('Unknown coalescent Laplace payload fields')
    try: json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError, OverflowError): raise ValueError('Inputs must be finite JSON values') from None
    cfg = {} if config is None else copy.deepcopy(config)
    if not isinstance(cfg, dict) or set(cfg) - CONFIG_KEYS: raise ValueError('Unknown coalescent Laplace settings')
    cfg.setdefault('laplace_s', [0.])
    s = cfg['laplace_s']
    if not isinstance(s, list) or not 1 <= len(s) <= LIMITS['max_laplace_points']: raise ValueError('laplace_s requires 1-64 arguments')
    cfg['laplace_s'] = [_number(v, 'laplace_s') for v in s]
    if len(set(cfg['laplace_s'])) != len(s): raise ValueError('laplace_s arguments must be unique')
    mu = _number(payload.get('mutation_rate_per_base'), 'mutation_rate_per_base')
    observation_model=payload.get('observation_model','complete_blocks')
    if observation_model not in ('complete_blocks','zero_truncated_blocks'):
        raise ValueError('observation_model must be complete_blocks or zero_truncated_blocks')
    if observation_model=='zero_truncated_blocks' or 'selection_source' in payload:
        _text(payload.get('selection_source'),'selection_source')
    for key in ('mutation_rate_source', 'block_source'): _text(payload.get(key), key)
    if payload.get('rate_unit') not in ('per_generation', 'per_coalescent_unit'): raise ValueError('Declare per_generation or per_coalescent_unit for every rate')
    assumptions = payload.get('assumptions')
    if not isinstance(assumptions, dict) or set(assumptions) != set(ASSUMPTIONS) or any(type(assumptions[k]) is not bool for k in ASSUMPTIONS):
        raise ValueError('Declare all five sampling assumptions as Boolean values')
    if 'provenance' in payload and not isinstance(payload['provenance'], dict): raise ValueError('provenance must be an object')
    models = copy.deepcopy(payload.get('models')); blocks = copy.deepcopy(payload.get('blocks'))
    if not isinstance(models, list) or not 1 <= len(models) <= LIMITS['max_models']: raise ValueError('Supply 1-16 fixed demographic candidates')
    mids = set()
    for model in models:
        if not isinstance(model, dict) or set(model) != {'model_id', 'parameter_source', *RATE_KEYS}: raise ValueError('Each candidate requires its ID, rate source and four explicit rates')
        mid = _text(model['model_id'], 'model_id', 200)
        if mid in mids: raise ValueError('Candidate IDs must be unique')
        mids.add(mid); _text(model['parameter_source'], 'parameter_source')
        for key in RATE_KEYS: model[key] = _number(model[key], key, key.startswith('coal_'))
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= LIMITS['max_blocks']: raise ValueError('Supply 1-20000 callable blocks including zero-mutation blocks')
    bids = set(); work = {}
    for block in blocks:
        if not isinstance(block, dict) or set(block) != {'block_id', 'pair_type', 'callable_length', 'mutation_count'}: raise ValueError('Each block requires ID, pair type, callable length and mutation count')
        bid = _text(block['block_id'], 'block_id', 200)
        if bid in bids: raise ValueError('Block IDs must be unique')
        bids.add(bid)
        if block['pair_type'] not in PAIR_TYPES: raise ValueError('pair_type must be AA, AB or BB')
        length = _integer(block['callable_length'], 'callable_length', LIMITS['max_callable_length'])
        if length == 0: raise ValueError('callable_length must be positive')
        count = _integer(block['mutation_count'], 'mutation_count', LIMITS['max_mutation_count'])
        if observation_model=='zero_truncated_blocks' and count==0:
            raise ValueError('zero_truncated_blocks requires every observed mutation_count > 0')
        if count > length: raise ValueError('Infinite-sites pairwise mutation count cannot exceed callable bases')
        key = (block['pair_type'], length); work[key] = max(work.get(key, 0), count + 1)
    if len(models)*sum(work.values()) > LIMITS['max_resolvent_steps']: raise ValueError('Count recurrence exceeds the declared local work budget')
    # The historical result adapter retains both analysis and flattened tables.
    # Reserve both copies before probability recurrences or diagnostic solves.
    export_bound=1048576+2*(len(models)*len(blocks)*1024+len(models)*len(work)*1024)
    if export_bound>LIMITS['max_export_bytes']:raise ValueError('Forward result export budget exceeded before calculation; reduce blocks or candidates')
    _sensitivity_plan(blocks,models,cfg,observation_model)
    prior = cfg.get('model_prior')
    if prior is not None:
        if not all(assumptions.values()): raise ValueError('Model posterior weights require every sampling assumption, including independence and ascertainment, to be explicitly confirmed')
        if not isinstance(prior, list) or len(prior) != len(models): raise ValueError('An explicit model prior must include every candidate exactly once')
        pids = []
        for row in prior:
            if not isinstance(row, dict) or set(row) != {'model_id', 'probability'}: raise ValueError('Prior rows require model_id and probability')
            pids.append(row['model_id']); row['probability'] = _number(row['probability'], 'model_prior.probability')
        if len(set(pids)) != len(pids) or set(pids) != mids: raise ValueError('Prior IDs must match all candidate IDs')
        total = math.fsum(r['probability'] for r in prior)
        if not math.isclose(total, 1., rel_tol=0., abs_tol=64*np.finfo(float).eps): raise ValueError('Explicit model probabilities must sum to one')
        for row in prior: row['probability'] /= total
    return blocks, models, mu, cfg, work


def _sensitivity_plan(blocks,models,cfg,observation_model):
    """Pure shape/declaration/work preflight; no solves, simulations or fitting."""
    d=cfg.get('sensitivity_diagnostics')
    if d is None:return {'enabled':False,'design':[],'resolvent_steps':0,'linear_solve_upper_bound':0}
    allowed={'enabled','clock_mode','fixed_clock_source','maximum_count','design','design_source','relative_rank_tolerance'}
    if not isinstance(d,dict) or set(d)-allowed:raise ValueError('Unknown sensitivity_diagnostics fields')
    d.setdefault('enabled',True)
    if type(d['enabled']) is not bool:raise ValueError('Sensitivity enabled must be Boolean')
    d.setdefault('clock_mode','joint_free')
    if d['clock_mode'] not in ('joint_free','external_fixed'):raise ValueError('Declare joint_free or external_fixed clock_mode')
    if d['clock_mode']=='external_fixed' and d['enabled']:_text(d.get('fixed_clock_source'),'fixed_clock_source')
    if 'fixed_clock_source' in d:
        _text(d['fixed_clock_source'],'fixed_clock_source')
        if d['clock_mode']!='external_fixed':raise ValueError('fixed_clock_source requires external_fixed clock_mode')
    d.setdefault('maximum_count',20)
    maximum=_integer(d['maximum_count'],'sensitivity maximum_count',LIMITS['max_diagnostic_count_bin'])
    if observation_model=='zero_truncated_blocks' and maximum==0:raise ValueError('Zero-truncated sensitivity bins must include a positive count')
    rtol=d.get('relative_rank_tolerance')
    if rtol is not None:
        rtol=_number(rtol,'relative_rank_tolerance',positive=True)
        if not np.finfo(float).eps<=rtol<1:raise ValueError('Rank tolerance is numerical and must lie in [binary64 epsilon,1)')
    if 'design' in d:
        _text(d.get('design_source'),'design_source')
        design=d['design']
        if not isinstance(design,list) or not 1<=len(design)<=LIMITS['max_diagnostic_designs']:raise ValueError('Supply a bounded sensitivity design')
    else:
        design=[{'pair_type':pair,'callable_length':length,'maximum_count':min(maximum,length)} for pair,length in sorted({(b['pair_type'],b['callable_length']) for b in blocks})]
        if len(design)>LIMITS['max_diagnostic_designs']:raise ValueError('Too many observed pair/length groups; supply a bounded explicit sensitivity design')
    keys=set();work={}
    for item in design:
        if not isinstance(item,dict) or set(item)!={'pair_type','callable_length','maximum_count'}:raise ValueError('Sensitivity design needs pair_type, callable_length and maximum_count')
        if item['pair_type'] not in PAIR_TYPES:raise ValueError('Unknown sensitivity pair_type')
        length=_integer(item['callable_length'],'sensitivity callable_length',LIMITS['max_callable_length'])
        if length==0:raise ValueError('Sensitivity callable_length must be positive')
        count=_integer(item['maximum_count'],'sensitivity maximum_count',min(length,LIMITS['max_diagnostic_count_bin']))
        if observation_model=='zero_truncated_blocks' and count==0:raise ValueError('Zero-truncated design requires positive count bins')
        key=(item['pair_type'],length)
        if key in keys:raise ValueError('Sensitivity pair/length designs must be unique')
        keys.add(key);work[key]=count+1
    for b in blocks:
        key=(b['pair_type'],b['callable_length']);work[key]=max(work.get(key,0),b['mutation_count']+1)
    steps=len(models)*sum(work.values()) if d['enabled'] else 0
    solves=12*steps+4*len(models)*len(work) if d['enabled'] else 0
    output_rows=len(models)*sum(item['maximum_count']+2 for item in design) if d['enabled'] else 0
    observed_rows=len(models)*len(blocks) if d['enabled'] else 0
    output_bound=1048576+2*(3072*output_rows+1024*observed_rows+4096*len(models)) if d['enabled'] else 0
    if output_bound>LIMITS['max_sensitivity_export_bytes']:raise ValueError('Sensitivity export budget exceeded before calculation; narrow blocks, count bins or candidates')
    if steps>LIMITS['max_sensitivity_steps'] or solves>LIMITS['max_sensitivity_linear_solves']:
        raise ValueError('Sensitivity recurrence exceeds the declared linear-solve work budget; narrow the supplied design or block set')
    return {'enabled':d['enabled'],'design':design,'resolvent_steps':steps,'linear_solve_upper_bound':solves,
            'clock_mode':d['clock_mode'],'fixed_clock_source':d.get('fixed_clock_source'),'relative_rank_tolerance':rtol,
            'count_bin_rows_upper_bound':output_rows,'observed_score_rows':observed_rows,'export_bytes_conservative_bound':output_bound,
            'design_source':d.get('design_source','Observed pair types and callable lengths; default count bin cap is a computational display setting, not a learned cutoff')}


def _generator(model):
    ca, cb, ab, ba = (model[k] for k in RATE_KEYS)
    return np.array([[-ca-2*ab, 2*ab, 0.], [ba, -ab-ba, ab], [0., 2*ba, -cb-2*ba]]), np.array([ca, 0., cb])


def validate_input(payload, config=None):
    """Shape, declaration and budget preflight only; no rates are fitted."""
    blocks, models, mu, cfg, work = _validate(payload, config)
    plan=_sensitivity_plan(blocks,models,cfg,payload.get('observation_model','complete_blocks'))
    return {'sample_n': 2, 'block_n': len(blocks), 'candidate_model_n': len(models),
            'resolvent_step_budget': len(models)*sum(work.values()),
            'laplace_argument_n': len(cfg['laplace_s']), 'rates_fitted': False,
            'native_dependencies_probed': False,'observation_model':payload.get('observation_model','complete_blocks'),
            'sensitivity_enabled':plan['enabled'],'sensitivity_resolvent_steps':plan['resolvent_steps'],
            'sensitivity_linear_solve_upper_bound':plan['linear_solve_upper_bound']}


def _reachable_system(model, pair_type):
    Q, q = _generator(model); initial = PAIR_TYPES.index(pair_type)
    reachable = {initial}; pending = [initial]
    while pending:
        i = pending.pop()
        for j in range(3):
            if j != i and Q[i,j] > 0 and j not in reachable: reachable.add(j); pending.append(j)
    can_absorb = {i for i in reachable if q[i] > 0}; previous = None
    while previous != can_absorb:
        previous = set(can_absorb)
        can_absorb.update(i for i in reachable if any(Q[i,j] > 0 for j in can_absorb if i != j))
    if reachable - can_absorb: raise ValueError('coalescence_not_almost_sure_for_initial_pair')
    indices = sorted(reachable)
    return Q[np.ix_(indices, indices)], q[indices], indices.index(initial), indices


def _factor(Q, q, rate):
    scale = max(float(np.max(np.abs(Q))), float(np.max(q)), rate)
    A = (rate/scale)*np.eye(len(Q))-Q/scale; rhs = q/scale
    condition = float(np.linalg.cond(A))
    if not math.isfinite(condition) or condition*64*np.finfo(float).eps >= 1:
        raise ValueError('resolvent_numerically_unresolved')
    with warnings.catch_warnings():
        warnings.simplefilter('error', linalg.LinAlgWarning)
        try: factor = linalg.lu_factor(A, check_finite=True)
        except (linalg.LinAlgWarning, linalg.LinAlgError) as exc: raise ValueError('resolvent_factorization_failed') from exc
    return factor, rhs, rate/scale, scale, condition


def _positive_solution(factor, rhs):
    v = linalg.lu_solve(factor, rhs)
    if not np.all(np.isfinite(v)) or np.any(v < 0): raise ValueError('resolvent_solution_not_nonnegative_finite')
    return v


def count_log_probabilities(model, pair_type, mutation_rate_block, maximum_count):
    """Return log P(K=k), k=0..maximum_count, by scaled resolvent recurrence."""
    Q, q, initial, states = _reachable_system(model, pair_type)
    if mutation_rate_block == 0: return [0.] + [-math.inf]*maximum_count
    factor, rhs, a, _, _ = _factor(Q,q,2*mutation_rate_block)
    v = _positive_solution(factor,rhs); scale = float(np.max(v))
    if scale <= 0: raise ValueError('mutation_probability_numerically_unresolved')
    logscale = math.log(scale); log_correction = 0.; v /= scale; result = []
    for k in range(maximum_count+1):
        result.append(logscale+math.log(v[initial]) if v[initial] > 0 else -math.inf)
        if k == maximum_count: break
        v = _positive_solution(factor,a*v); scale = float(np.max(v))
        if scale <= 0: raise ValueError('mutation_probability_numerically_unresolved')
        increment = math.log(scale)-log_correction
        updated = logscale+increment; log_correction = (updated-logscale)-increment
        logscale = updated; v /= scale
    if any(x > 256*np.finfo(float).eps for x in result): raise ValueError('mutation_probability_exceeds_one')
    return [min(0.,x) for x in result]


def positive_count_selection(model,pair_type,mutation_rate_block):
    """Stable log P(K>0) = log(lambda alpha A^-1 1), without 1-rounded-P0."""
    if mutation_rate_block==0:raise ValueError('zero_probability_selection_event')
    Q,q,initial,_=_reachable_system(model,pair_type)
    lam=2*mutation_rate_block
    factor,_,_,scale,condition=_factor(Q,q,lam)
    g=_positive_solution(factor,np.ones(len(Q)))
    value=math.log(lam)-math.log(scale)+math.log(float(g[initial]))
    if value>256*np.finfo(float).eps:raise ValueError('selection_probability_exceeds_one')
    value=min(0.,value);p=math.exp(value)
    return {'log_selection_probability':value,'selection_probability':p,
            'selection_probability_underflow':p==0.,'resolvent_condition':condition,
            'selection_event':'K>0','normalization_method':'lambda alpha (lambda I - Q)^-1 1; no subtraction of rounded P0'}


def conditional_count_log_probabilities(model,pair_type,mutation_rate_block,maximum_count):
    """Count log probabilities conditioned only on the declared event K>0.

    Pull the scalar lambda/scale out of each solve into the log accumulator so
    extremely small clocks do not underflow the recurrence before conditioning.
    """
    selection=positive_count_selection(model,pair_type,mutation_rate_block)
    Q,q,initial,_=_reachable_system(model,pair_type)
    lam=2*mutation_rate_block
    factor,rhs,_,scale,_=_factor(Q,q,lam)
    v=_positive_solution(factor,rhs);normalizer=float(np.max(v))
    if normalizer<=0:raise ValueError('mutation_probability_numerically_unresolved')
    logscale=math.log(normalizer);v/=normalizer;result=[-math.inf]
    for _ in range(1,maximum_count+1):
        v=_positive_solution(factor,v);normalizer=float(np.max(v))
        if normalizer<=0:raise ValueError('mutation_probability_numerically_unresolved')
        logscale+=math.log(lam)-math.log(scale)+math.log(normalizer);v/=normalizer
        raw=logscale+math.log(float(v[initial])) if v[initial]>0 else -math.inf
        value=raw-selection['log_selection_probability']
        if value>256*np.finfo(float).eps*max(1.,abs(raw),abs(selection['log_selection_probability'])):
            raise ValueError('conditional_probability_exceeds_one')
        result.append(min(0.,value))
    return result,selection


def _forward(model, pair_type, arguments):
    Q,q,initial,states = _reachable_system(model,pair_type)
    factor, rhs, _, scale, condition = _factor(Q,q,0.)
    absorption = float(_positive_solution(factor,rhs)[initial])
    if not math.isclose(absorption,1.,rel_tol=1e-9,abs_tol=1e-12): raise ValueError('absorption_normalization_numerically_unresolved')
    mean_scaled = float(_positive_solution(factor,np.ones(len(Q)))[initial]); mean = mean_scaled/scale
    rows = []
    for s in arguments:
        values = []
        for rate in (s,2*s):
            f,rhs,_,_,cond = _factor(Q,q,rate)
            value = float(_positive_solution(f,rhs)[initial])
            if value > 1+256*np.finfo(float).eps: raise ValueError('laplace_transform_exceeds_one')
            values.append(min(1.,value))
        rows.append({'pair_type':pair_type,'s':s,'coalescence_time_transform':values[0],'total_branch_length_transform':values[1]})
    return rows, {'pair_type':pair_type,'reachable_states':[PAIR_TYPES[i] for i in states],
                  'absorption_probability':absorption,'mean_coalescence_time':mean if math.isfinite(mean) else None,
                  'mean_coalescence_time_log':math.log(mean_scaled)-math.log(scale),
                  'zero_argument_resolvent_condition':condition}


def analyze(payload, config=None, outdir=None):
    blocks,models,mu,cfg,work = _validate(payload,config)
    observation_model=payload.get('observation_model','complete_blocks')
    model_rows=[]; block_rows=[]; curves=[]; geometries=[]; failures=[]; selections=[]
    observed_pairs = [p for p in PAIR_TYPES if any(b['pair_type']==p for b in blocks)]
    for model in models:
        mid=model['model_id']; cache={}; logs=[]; zero=False; unresolved=False
        for pair in observed_pairs:
            try:
                forward,geometry=_forward(model,pair,cfg['laplace_s'])
                curves += [{**r,'model_id':mid} for r in forward];geometries.append({**geometry,'model_id':mid})
            except (ValueError,OverflowError,FloatingPointError) as exc:
                failures.append({'model_id':mid,'pair_type':pair,'stage':'forward','reason':str(exc)});unresolved=True
        for (pair,length),steps in work.items():
            try:
                if observation_model=='zero_truncated_blocks':
                    cache[pair,length],selection=conditional_count_log_probabilities(model,pair,mu*length,steps-1)
                    selections.append({'model_id':mid,'pair_type':pair,'callable_length':length,'status':'complete',**selection})
                else:cache[pair,length]=count_log_probabilities(model,pair,mu*length,steps-1)
            except (ValueError,OverflowError,FloatingPointError) as exc:
                cache[pair,length]=None;unresolved=True
                failures.append({'model_id':mid,'pair_type':pair,'callable_length':length,'stage':'count_probability','reason':str(exc)})
                if observation_model=='zero_truncated_blocks':selections.append({'model_id':mid,'pair_type':pair,'callable_length':length,'status':'unavailable','reason':str(exc)})
        for block in blocks:
            values=cache[block['pair_type'],block['callable_length']]
            logp=None if values is None else values[block['mutation_count']]
            status='unavailable' if logp is None else 'zero_probability' if logp == -math.inf else 'complete'
            if status=='zero_probability':zero=True
            if status=='complete':logs.append(logp)
            p=None if logp is None else math.exp(logp)
            block_rows.append({**block,'model_id':mid,'status':status,'probability':p,
                               'log_probability':logp if status=='complete' else None,
                               'probability_underflow':bool(status=='complete' and p==0)})
        status='unavailable' if unresolved else 'zero_likelihood' if zero else 'complete'
        model_rows.append({'model_id':mid,'status':status,'log_score':math.fsum(logs) if status=='complete' else None,
                           'planned_block_n':len(blocks),'available_block_n':sum(r['model_id']==mid and r['status']!='unavailable' for r in block_rows),
                           'zero_probability_block_n':sum(r['model_id']==mid and r['status']=='zero_probability' for r in block_rows),
                           'relative_likelihood_to_best_evaluable':None,'log_relative_likelihood_to_best_evaluable':None,
                           'relative_likelihood_underflow':False,'posterior_model_probability':None,
                           'log_posterior_model_probability':None,'posterior_probability_underflow':False,
                           'parameter_source':model['parameter_source']})
    finite=[r['log_score'] for r in model_rows if r['status']=='complete']; best=max(finite) if finite else None
    for row in model_rows:
        if row['status']=='complete':
            delta=row['log_score']-best;value=math.exp(delta)
            row.update(relative_likelihood_to_best_evaluable=value,log_relative_likelihood_to_best_evaluable=delta,relative_likelihood_underflow=value==0)
        elif row['status']=='zero_likelihood' and best is not None:row['relative_likelihood_to_best_evaluable']=0.
    posterior_status='not_requested'
    if cfg.get('model_prior') is not None:
        prior={r['model_id']:r['probability'] for r in cfg['model_prior']}
        posterior_status='not_computed_incomplete_model_family' if any(r['status']=='unavailable' for r in model_rows) else 'available'
        if posterior_status=='available':
            eligible=[r['log_score'] for r in model_rows if r['status']=='complete' and prior[r['model_id']]>0]
            center=max(eligible) if eligible else 0.
            values=[(r['log_score']-center)+math.log(prior[r['model_id']]) if r['status']=='complete' and prior[r['model_id']]>0 else -math.inf for r in model_rows]
            norm=float(special.logsumexp(values))
            if not math.isfinite(norm):posterior_status='not_computed_zero_prior_predictive_probability'
            else:
                for row,value in zip(model_rows,values):
                    logweight=value-norm;weight=math.exp(logweight)
                    row.update(posterior_model_probability=weight,log_posterior_model_probability=logweight if math.isfinite(logweight) else None,
                               posterior_probability_underflow=bool(math.isfinite(logweight) and weight==0))
    sampling=all(payload['assumptions'].values())
    result={'schema':SCHEMA,'method_id':METHOD_ID,'status':'complete' if all(r['status']=='complete' for r in model_rows) else 'partial',
            'rows':model_rows,'tables':{'candidate_models':model_rows,'block_probabilities':block_rows,'laplace_curves':curves,'forward_diagnostics':geometries,'failures':failures,'selection_probabilities':selections},
            'summary':{'candidate_model_n':len(models),'planned_block_n':len(blocks),'complete_model_n':sum(r['status']=='complete' for r in model_rows),
                       'score_interpretation':('independent_zero_truncated_block_log_likelihood_under_declared_model' if observation_model=='zero_truncated_blocks' else 'independent_block_log_likelihood_under_declared_model') if sampling else 'composite_working_model_log_score',
                       'posterior_model_weights_status':posterior_status,'absolute_history_inferred':False,'parameters_fitted':False,
                       'rate_unit':payload['rate_unit'],'zero_mutation_blocks':sum(b['mutation_count']==0 for b in blocks),
                       'observation_model':observation_model,'selection_event':'K>0' if observation_model=='zero_truncated_blocks' else None},
            'scope':'Fixed time-homogeneous two-lineage/two-deme neutral candidates; no inferred split, bottleneck, domestication event, natural selection or causal regulation.',
            'identifiability':{'common_rate_scale_from_counts':'not_identifiable_without_a_fixed_clock',
                'invariance':'Multiplying every coalescence, backward migration and mutation rate by the same positive constant preserves every block-count probability.',
                'clock_origin':payload['mutation_rate_source'],'candidate_exhaustiveness_established':False,
                'finite_candidate_posterior_scope':'Only the supplied fixed model list and explicit prior, conditional on the declared sampling model; no Bayes factor over fitted continuous histories.'},
            'config':cfg,'parameters':models,'assumptions':copy.deepcopy(payload['assumptions']),
            'parameter_strategy':{'estimation':'No optimization or MCMC; all four rates and clock are explicit input','laplace_s_default':'[0] tests probability normalization; positive display arguments are user specified','model_prior_default':None},
            'numerical_policy':{'solve':'Reachable-state LU resolvents, scaled recurrence vectors and log probabilities; no explicit matrix inverse',
                'condition_rejection':'64 * binary64_epsilon * resolvent_condition >= 1','roundoff_probability_guard':'256 * binary64_epsilon; no biological interpretation'},
            'provenance':{'input_sha256':hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest(),
                          'block_source':payload['block_source'],'selection_source':payload.get('selection_source'),
                          'source':copy.deepcopy(payload.get('provenance',{}))},
            'limits':LIMITS,'formulas':FORMULAS,'references':REFERENCES}
    plan=_sensitivity_plan(blocks,models,cfg,observation_model)
    if plan['enabled']:
        from coalescent_sensitivity import evaluate_family
        diagnosis=evaluate_family(payload,plan['design'],clock_fixed=plan['clock_mode']=='external_fixed',
          relative_rank_tolerance=plan['relative_rank_tolerance'],fixed_clock_source=plan['fixed_clock_source'])
        result['sensitivity_diagnostics']=diagnosis
        result['summary']['sensitivity_status']=diagnosis['status']
        result['tables']['sensitivity_models']=[{k:v for k,v in row.items() if k not in ('rows','probability_jacobian_log_parameters','observed_block_scores','design_diagnostics')} for row in diagnosis['models']]
        result['tables']['sensitivity_count_bins']=[{'model_id':row['model_id'],**binrow} for row in diagnosis['models'] for binrow in row.get('rows',[])]
        result['tables']['sensitivity_observed_scores']=[{'model_id':row['model_id'],**score} for row in diagnosis['models'] for score in row.get('observed_block_scores',[])]
        # A valid forward probability is not erased by an unavailable optional
        # diagnostic. These statuses are recorded separately.
    else:result['summary']['sensitivity_status']='not_requested'
    result['diagnostic_plan']=plan
    # The full adapter duplicates selected analysis fields into tables; its
    # conservative preflight is supplemented by this finite actual-size guard.
    body=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    if len(body.encode('utf8'))>LIMITS['max_export_bytes']:raise ValueError('Actual serialized coalescent result exceeds export budget; no output written')
    if outdir is not None:
        from gxe_mixed import _write
        dest=Path(outdir);dest.mkdir(parents=True,exist_ok=True)
        for name,rows in result['tables'].items():_write(dest/(name+'.tsv'),rows)
        result['files']=[name+'.tsv' for name in result['tables']]+['coalescent_laplace.json','coalescent_laplace_replay.json']
        (dest/'coalescent_laplace_replay.json').write_text(json.dumps({'payload':payload,'config':cfg},ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        (dest/'coalescent_laplace.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return result


def example():
    return {'blocks':[{'block_id':'synthetic_'+str(i+1),'pair_type':PAIR_TYPES[i%3],'callable_length':100,'mutation_count':i%4} for i in range(9)],
            'models':[{'model_id':'symmetric_background','coal_rate_A':1.,'coal_rate_B':1.,'migration_A_to_B':.2,'migration_B_to_A':.2,'parameter_source':'Prespecified synthetic reference in coalescent units'},
                      {'model_id':'asymmetric_background','coal_rate_A':.8,'coal_rate_B':1.2,'migration_A_to_B':.1,'migration_B_to_A':.3,'parameter_source':'Prespecified synthetic alternative; not estimated rice history'}],
            'mutation_rate_per_base':.005,'mutation_rate_source':'Synthetic mutation clock per coalescent time unit and callable base',
            'rate_unit':'per_coalescent_unit','block_source':'Synthetic pairwise mutation counts including invariant callable blocks',
            'assumptions':{key:True for key in ASSUMPTIONS},'provenance':{'synthetic':True}}


def _native_entry():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',required=True);parser.add_argument('--outdir',required=True)
    from numeric_json import loads as load_scientific_json
    args=parser.parse_args();document=load_scientific_json(Path(args.input).read_text(encoding='utf-8'));request=document.get('request',document)
    result=analyze(request.get('payload',request),request.get('config') if 'payload' in request else None,args.outdir)
    print(json.dumps(result['summary'],ensure_ascii=False))

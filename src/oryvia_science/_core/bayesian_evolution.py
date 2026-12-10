"""Bayesian evolution with an explicit tree or temporal allele-copy counts.

``bayesian_phylogeny`` conditions on a supplied, rooted, branch-length Newick
tree. Brownian covariance is constructed from shared root-to-tip paths. The
reference prior p(mu, rate) proportional to 1/rate gives an exact inverse-gamma
rate posterior and Student root-location posterior; no tree is inferred here.

``bayesian_selection`` sums a finite diploid Wright--Fisher hidden Markov
model over all 2*Ne+1 allele-count states. It integrates a declared proper
discrete s prior, initial-state prior and binomial observation likelihood.
This is exact finite-state arithmetic, not a diffusion or MLE approximation.
No host kinship matrix, carrier panel or cross-sectional frequencies are
silently interpreted as a tree or as time-series data.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

import numpy as np
from scipy import linalg, special, stats

SCHEMA = "oryvia.bayesian_evolution.v1"
MAX_TIPS = 200
MAX_TREE_CHARACTERS = 50_000
MAX_NE = 100
MAX_GRID = 301
MAX_TIMEPOINTS = 64
MAX_GENERATION_SPAN = 10_000
MAX_SELECTION_WORK = 250_000_000
PHYLOGENY_KEYS = {"tree_newick", "tip_ids", "values", "trait_name", "trait_unit",
                  "branch_length_unit", "provenance"}
SELECTION_KEYS = {"generations", "allele_counts", "sample_sizes", "Ne", "ploidy",
                  "sample_unit", "allele_name", "population_label", "provenance"}
PHYLOGENY_CONFIG_KEYS = {"method", "credible_mass"}
SELECTION_CONFIG_KEYS = PHYLOGENY_CONFIG_KEYS | {"s_grid", "s_prior_weights", "h", "initial_state_prior"}
PHYLOGENY_FORMULAS = [{'id': 'phylo_likelihood',
  'expression': 'y | mu,q,tree ~ Normal(mu*1, q*C_tree)',
  'latex': 'y\\mid\\mu,q,\\mathcal T\\sim N_n(\\mu\\mathbf1,qC_{\\mathcal T}),\\quad (C_{\\mathcal '
           'T})_{ij}=\\ell(\\mathrm{root}\\to\\mathrm{MRCA}(i,j)),\\quad p(\\mu,q)\\propto q^{-1}',
  'meaning': 'y contains n observed continuous tip traits in the supplied tip order; mu is the root location, q>0 the Brownian variance '
             'rate, and C_tree the shared root-to-most-recent-common-ancestor path length. Diagonal entries are full root-to-tip lengths. '
             'The reference prior is flat in mu and proportional to 1/q.',
  'units': 'mu and y: trait units; C_tree: supplied branch-length units; q: trait-unit squared per branch-length unit.',
  'assumptions': 'A supplied rooted tree, positive-definite C_tree, n>=3 and a nonconstant observed trait. Tree and measurement-error '
                 'uncertainty are not integrated.',
  'reference_ids': ['Felsenstein1985', 'BDA3'],
  'symbols': {'y': 'n by 1 observed continuous trait vector in exact supplied tip order',
              'n': 'number of supplied observed tips',
              'mu': 'scalar Brownian root-location parameter',
              'q': 'positive scalar constant Brownian variance rate',
              'C_T': 'n by n fixed shared-root-path covariance shape from the supplied rooted branch-length tree',
              'MRCA_i_j': 'most recent common ancestor of tips i and j',
              'one': 'n by 1 vector of ones',
              'p_mu_q': 'improper reference prior, flat in mu and proportional to 1/q'},
  'reference_urls': ['https://www.journals.uchicago.edu/doi/10.1086/284325', 'https://sites.stat.columbia.edu/gelman/book/']},
 {'id': 'phylo_location',
  'expression': "m=(1' C_tree^-1 y)/(1' C_tree^-1 1); S=(y-m1)' C_tree^-1 (y-m1)",
  'latex': 'I_\\mu=\\mathbf1^\\top C_{\\mathcal T}^{-1}\\mathbf1,\\quad m=I_\\mu^{-1}\\mathbf1^\\top C_{\\mathcal T}^{-1}y,\\quad '
           'S=(y-m\\mathbf1)^\\top C_{\\mathcal T}^{-1}(y-m\\mathbf1)',
  'meaning': 'm is the generalized-least-squares root-location estimate; I_mu is its information factor before multiplication by q^-1; S '
             'is the residual quadratic form used by both marginal posteriors.',
  'units': 'I_mu: inverse branch-length units; m: trait units; S: trait-unit squared per branch-length unit.',
  'reference_ids': ['BDA3'],
  'symbols': {'C_T': 'n by n known positive-definite Brownian covariance shape',
              'one_y': 'n by 1 vectors of ones and observed tip traits',
              'I_mu': 'scalar root-location information factor before division by q',
              'm': 'scalar generalized-least-squares root-location estimate',
              'S': 'positive scalar covariance-whitened residual quadratic form'},
  'assumptions': ['The supplied rooted tree and branch lengths are fixed; one continuous nonconstant trait follows a constant-rate '
                  'Brownian Gaussian model.',
                  'The prior is p(mu,q) proportional to 1/q and n>=3. Covariance whitening accounts for this tree shape, not tree or '
                  'measurement-error uncertainty.'],
  'reference_urls': ['https://sites.stat.columbia.edu/gelman/book/', 'https://www.journals.uchicago.edu/doi/10.1086/284325']},
 {'id': 'phylo_rate',
  'expression': 'q | y,tree ~ InvGamma((n-1)/2,S/2), with density proportional to q^(-a-1)*exp(-b/q)',
  'latex': 'q\\mid y,\\mathcal T\\sim\\operatorname{InvGamma}(a,b),\\quad a=(n-1)/2,\\quad b=S/2,\\quad f(q)\\propto q^{-a-1}e^{-b/q}\\ '
           '(q>0)',
  'meaning': 'a is the shape and b the inverse-gamma scale in this stated density parameterization. The posterior is proper for the '
             'admitted inputs; its mean exists only for a>1 and variance only for a>2. Quantiles remain defined when these moments do not '
             'exist.',
  'units': 'q and b: trait-unit squared per branch-length unit; a is dimensionless.',
  'reference_ids': ['BDA3'],
  'symbols': {'q': 'positive Brownian variance-rate random variable',
              'n': 'number of aligned observed tree tips',
              'S': 'positive GLS residual quadratic form from the supplied tree model',
              'a': 'inverse-gamma shape (n-1)/2',
              'b': 'inverse-gamma scale S/2 in the explicitly stated exp(-b/q) density'},
  'assumptions': ['The posterior follows the fixed positive-definite Brownian tree covariance and reference prior p(mu,q) proportional to '
                  '1/q.',
                  'Admitted inputs have n>=3 and S>0, yielding a proper posterior. Posterior moments are not reported as finite when their '
                  'shape conditions fail.',
                  'Rate uncertainty does not include uncertainty in topology, branch lengths, trait measurement error or a non-Brownian '
                  'evolutionary mechanism.'],
  'reference_urls': ['https://sites.stat.columbia.edu/gelman/book/']},
 {'id': 'phylo_root',
  'expression': 'mu | y,tree ~ Student_t(df=n-1,location=m,scale=sqrt(S/((n-1)*I_mu)))',
  'latex': '\\mu\\mid y,\\mathcal T\\sim t_{n-1}\\!\\left(m,\\sqrt{\\frac{S}{(n-1)I_\\mu}}\\right)',
  'meaning': 'The second argument is the univariate Student scale, not its standard deviation. The root-location interval is an '
             'equal-tailed quantile interval at the requested credible mass; its variance exists for n>3.',
  'units': 'Location, scale and interval endpoints: trait units.',
  'reference_ids': ['BDA3'],
  'symbols': {'mu': 'scalar root-location parameter of the fixed-tree Brownian mean model',
              'm': 'GLS root-location estimate',
              'n_minus_1': 'Student degrees of freedom',
              'S': 'GLS residual quadratic form',
              'I_mu': 'root-location information factor before multiplying by 1/q',
              'sqrt_term': 'Student scale parameter, not its standard deviation'},
  'assumptions': ['The result integrates q analytically under the reference prior and conditions on the supplied rooted tree and '
                  'branch-length units.',
                  'Requested intervals use equal-tailed Student quantiles; the scale is not relabelled as a Gaussian standard error.',
                  'This is a root-location posterior, not a reconstruction of every ancestral node, divergence-time estimate or '
                  'causal-variant effect.'],
  'reference_urls': ['https://sites.stat.columbia.edu/gelman/book/', 'https://www.journals.uchicago.edu/doi/10.1086/284325']}]
SELECTION_FORMULAS = [{'id': 'wf_fitness',
  'expression': 'w_aa=1; w_Aa=1+h*s; w_AA=1+s; selected_frequency_s(p)=[p^2*(1+s)+p*(1-p)*(1+h*s)]/[p^2*(1+s)+2*p*(1-p)*(1+h*s)+(1-p)^2]',
  'latex': 'w_{aa}=1,\\quad w_{Aa}=1+hs,\\quad w_{AA}=1+s,\\qquad '
           'p_s^\\star(p)=\\frac{p^2(1+s)+p(1-p)(1+hs)}{p^2(1+s)+2p(1-p)(1+hs)+(1-p)^2}',
  'meaning': 'p is the population frequency of allele A before viability selection; p_s^star(p) is the frequency after selection and '
             'before Wright-Fisher reproduction. s>-1 is the dimensionless relative AA fitness increment and h in [0,1] is the supplied '
             'dominance coefficient. The star labels a function and is not multiplication.',
  'units': 'Allele frequencies, relative fitnesses, s and h are dimensionless; one transition is one generation.',
  'reference_ids': ['Mathieson2013', 'Jewett2016'],
  'symbols': {'p': 'latent population A-allele frequency before selection',
              's': 'fixed candidate relative AA homozygote fitness increment, greater than -1',
              'h': 'fixed supplied dominance coefficient in [0,1]',
              'w_aa_w_Aa_w_AA': 'relative genotype viabilities 1, 1+hs and 1+s',
              'p_s_star': 'post-viability-selection frequency of A, before finite Wright–Fisher reproduction'},
  'assumptions': ['A single biallelic diploid locus, random mating and Hardy–Weinberg genotype frequencies enter the stated selection '
                  'step.',
                  'Genotype fitnesses remain positive and are fixed across generations; mutation, migration and changing population '
                  'history are absent.',
                  'h=.5 is a declared additive-fitness convention, not inferred dominance; relative selection does not establish a causal '
                  'trait mechanism.'],
  'reference_urls': ['https://doi.org/10.1534/genetics.112.147611', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC5062326/']},
 {'id': 'wf_transition',
  'expression': 'P_s(i,j)=BinomialPMF(j;2*Ne,selected_frequency_s(i/(2*Ne))); a d-generation transition is the matrix power P_s^d',
  'latex': 'P_s(i,j)=\\binom{2N_e}{j}\\left[p_s^\\star\\!\\left(\\frac{i}{2N_e}\\right)\\right]^j\\left[1-p_s^\\star\\!\\left(\\frac{i}{2N_e}\\right)\\right]^{2N_e-j},\\quad '
           'P_s^{(d)}=P_s^d',
  'meaning': 'N_e is the supplied constant integer effective number of diploid individuals; i,j in {0,...,2N_e} count population allele '
             'copies. P_s is row-stochastic and its d-th matrix power propagates over d integer generations. States 0 and 2N_e are '
             'absorbing; endpoint binomial probabilities use their limiting values.',
  'units': 'States: allele-copy counts; d: generations; transition entries: probabilities.',
  'assumptions': 'Random mating and Wright-Fisher reproduction with fixed N_e,s,h; mutation, migration and changing demography are absent.',
  'reference_ids': ['Mathieson2013', 'Jewett2016'],
  'symbols': {'N_e': 'fixed integer effective number of diploid individuals; not the sample size',
              'i_j': 'population A-copy states in {0,...,2N_e}',
              'P_s': '(2N_e+1) by (2N_e+1) row-stochastic one-generation transition matrix at fixed s and h',
              'p_s_star': 'selected allele-frequency function from the genotype-fitness formula',
              'd': 'strictly positive integer generation gap',
              'P_s_d': 'd-th matrix power, not entrywise exponentiation'},
  'reference_urls': ['https://doi.org/10.1534/genetics.112.147611', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC5062326/']},
 {'id': 'wf_observation',
  'expression': 'k_t | j_t ~ Binomial(n_t,j_t/(2*Ne)); sample sizes n_t count allele copies',
  'latex': 'e_t(j)=\\Pr(k_t\\mid j_t=j)=\\binom{n_t}{k_t}\\left(\\frac{j}{2N_e}\\right)^{k_t}\\left(1-\\frac{j}{2N_e}\\right)^{n_t-k_t}',
  'meaning': 'At observation t, k_t is the observed number of A copies among n_t sampled allele copies, not n_t diploid individuals. The '
             'emission model is binomial conditional on the latent population count j; it does not include finite-sampling depletion or '
             'genotype-read error.',
  'units': 'k_t,n_t,j: allele-copy counts; e_t: probability mass.',
  'reference_ids': ['Bollback2008', 'Jewett2016'],
  'symbols': {'t': 'observation-time index',
              'j': 'latent population A-copy count at that generation',
              'n_t': 'observed sample size in allele copies',
              'k_t': 'observed A copies among those n_t sampled copies',
              'e_t_j': 'binomial emission probability for the observed sample count conditional on state j'},
  'assumptions': ['Sampling is binomial conditional on the latent population frequency; sample sizes count allele copies, not diploid '
                  'individuals.',
                  'Observation samples are conditionally independent given the latent path; finite-population depletion, read errors and '
                  'nonrandom sampling are not modelled.',
                  'Boundary emissions are evaluated by their binomial limiting values. Sample sizes do not determine N_e.'],
  'reference_urls': ['https://pmc.ncbi.nlm.nih.gov/articles/PMC2390626/', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC5062326/']},
 {'id': 'wf_bayes',
  'expression': 'L(s)=sum_over_j0...jT pi0(j0)*product_t e_t(jt)*product_t>=1 (P_s^gap_t)[j[t-1],jt]; posterior(s_g)=a_g*L(s_g)/sum_l '
                'a_l*L(s_l)',
  'latex': 'L(s)=\\sum_{j_0=0}^{2N_e}\\cdots\\sum_{j_T=0}^{2N_e}\\pi_0(j_0)\\prod_{t=0}^{T}e_t(j_t)\\prod_{t=1}^{T}[P_s^{d_t}]_{j_{t-1},j_t},\\quad '
           'd_t=g_t-g_{t-1},\\qquad \\Pr(s=s_g\\mid k)=\\frac{a_gL(s_g)}{\\sum_\\ell a_\\ell L(s_\\ell)}',
  'meaning': 'g_0<...<g_T are observed integer generations and d_t their positive gaps. pi_0 is a normalized prior over latent allele-copy '
             'counts at the first observed generation g_0. The supplied finite s grid has normalized nonnegative prior masses a_g summing '
             'to one; default masses are equal per node, including on an irregular grid. The posterior integrates this discrete prior, '
             'conditional on fixed N_e and h.',
  'units': 'g_t,d_t: generations; pi_0,a_g and the posterior: probability masses.',
  'assumptions': 'The log-domain forward recursion sums latent paths within the declared finite model, subject to floating-point arithmetic; it is not integration of a '
                 'continuous prior or uncertainty in N_e, h or demography.',
  'reference_ids': ['Jewett2016'],
  'symbols': {'g_t': 'strictly increasing observed integer generations',
              'T': 'last observation index, giving T+1 observation times',
              'd_t': 'generation gap g_t-g_(t-1)',
              'j_t': 'latent population copy state at observation t',
              'pi_0': 'normalized prior over all 2N_e+1 states at the FIRST observed generation',
              'L_s': 'observed temporal allele-count likelihood after summing latent paths',
              's_g': 'one node of the declared finite selection grid',
              'a_g': 'normalized nonnegative prior mass on grid node s_g; equal default mass per node is not a uniform continuous density'},
  'reference_urls': ['https://pmc.ncbi.nlm.nih.gov/articles/PMC5062326/']}]
REFERENCES = [
    {"id": "Felsenstein1985", "title": "Phylogenies and the Comparative Method",
     "doi": "10.1086/284325", "url": "https://www.journals.uchicago.edu/doi/10.1086/284325",
     "supports": "Brownian trait variation conditioned on known tree topology and branch lengths; the reference-prior posterior is the analytic extension implemented here."},
    {"id": "BDA3", "title": "Bayesian Data Analysis, third edition, Chapter 14",
     "url": "https://sites.stat.columbia.edu/gelman/book/",
     "supports": "Gaussian regression reference prior and exact Student/inverse-gamma posterior after covariance whitening."},
    {"id": "Bollback2008", "title": "Estimation of 2Nes From Temporal Allele Frequency Data",
     "doi": "10.1534/genetics.107.085019", "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC2390626/",
     "supports": "Temporal allele-frequency hidden states and binomial sample emissions; the paper uses a diffusion likelihood, whereas this module sums a small exact finite-state Wright--Fisher model and a proper discrete prior."},
    {"id": "Mathieson2013", "title": "Estimating selection coefficients in spatially structured populations from time series data of allele frequencies",
     "doi": "10.1534/genetics.112.147611", "url": "https://doi.org/10.1534/genetics.112.147611",
     "supports": "Binomial Wright--Fisher allele-count transitions; this module uses a fixed diploid dominance coefficient and a supplied effective population size."},
    {"id": "Jewett2016", "title": "The Effects of Population Size Histories on Estimates of Selection Coefficients from Time-Series Genetic Data",
     "doi": "10.1093/molbev/msw173", "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC5062326/",
     "supports": "Exact discrete Wright--Fisher hidden Markov likelihood with binomial emissions and repeated vector-matrix propagation across generations; Bayesian integration over the declared s grid is added in this module."},
]


def _number(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(name + " must be a finite number")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(name + " must be a finite number") from None
    if not math.isfinite(out):
        raise ValueError(name + " must be a finite number")
    return out


def _integer(value, name, lo, hi):
    out = _number(value, name)
    if out != int(out) or not lo <= out <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return int(out)


def _text(value, name, default=""):
    if value is None:
        return default
    if not isinstance(value, str) or len(value) > MAX_TREE_CHARACTERS:
        raise ValueError(name + " must be text")
    return value.strip()


def _mapping(value, name, keys):
    if not isinstance(value, dict):
        raise ValueError(name + " must be an object")
    unknown = set(value) - keys
    if unknown:
        raise ValueError("Unknown " + name + " fields: " + ", ".join(sorted(unknown)))
    return value


def _sequence(value, name, maximum):
    if isinstance(value, (str, bytes, dict)):
        raise ValueError(name + " must be a sequence")
    try:
        out = list(value)
    except (TypeError, ValueError):
        raise ValueError(name + " must be a sequence") from None
    if not 1 <= len(out) <= maximum:
        raise ValueError(f"{name} requires 1 to {maximum} entries")
    return out


def _digest(payload, cfg):
    try:
        raw = json.dumps({"payload": payload, "config": cfg}, ensure_ascii=False,
                         sort_keys=True, allow_nan=False, default=lambda x: x.tolist()).encode("utf-8")
    except (TypeError, ValueError, AttributeError):
        raise ValueError("Input must be finite JSON-compatible data") from None
    return hashlib.sha256(raw).hexdigest()


def parameters(method_id, config=None):
    """Return validated settings, including each declared prior's provenance."""
    if method_id not in ("bayesian_phylogeny", "bayesian_selection"):
        raise ValueError("Unknown Bayesian evolution method")
    allowed = SELECTION_CONFIG_KEYS if method_id == "bayesian_selection" else PHYLOGENY_CONFIG_KEYS
    cfg = dict(_mapping({} if config is None else config, "Bayesian evolution config", allowed))
    if cfg.get("method", method_id) != method_id:
        raise ValueError("method does not match the requested analysis")
    mass = _number(cfg.get("credible_mass", .95), "credible_mass")
    if not 0 < mass < 1:
        raise ValueError("credible_mass must lie strictly between zero and one")
    cfg.update(method=method_id, credible_mass=mass)
    if method_id == "bayesian_selection":
        h = _number(cfg.get("h", .5), "h")
        if not 0 <= h <= 1:
            raise ValueError("h must lie in [0, 1]")
        raw = _sequence(cfg.get("s_grid", np.linspace(-.2, .2, 101).tolist()), "s_grid", MAX_GRID)
        grid = np.array([_number(v, "s_grid") for v in raw])
        if len(grid) < 3 or not np.all(np.diff(grid) > 0) or grid[0] <= -1:
            raise ValueError("s_grid needs at least three strictly increasing values greater than -1")
        if not np.isfinite(1 + grid).all() or not np.isfinite(1 + h * grid).all():
            raise ValueError("s_grid implies nonfinite fitness")
        if "s_prior_weights" in cfg:
            w = np.array([_number(v, "s_prior_weights") for v in _sequence(cfg["s_prior_weights"], "s_prior_weights", MAX_GRID)])
            if len(w) != len(grid) or np.any(w < 0) or not np.any(w > 0):
                raise ValueError("s_prior_weights must be nonnegative, sum positive, and match s_grid")
            w = w / w.max()
            w = w / w.sum()
        else:
            w = np.ones(len(grid)) / len(grid)
        initial = cfg.get("initial_state_prior", "uniform")
        if not isinstance(initial, str):
            initial = [_number(v, "initial_state_prior") for v in _sequence(initial, "initial_state_prior", 2 * MAX_NE + 1)]
        elif initial != "uniform":
            raise ValueError("initial_state_prior must be 'uniform' or a state-probability sequence")
        cfg.update(s_grid=grid.tolist(), s_prior_weights=w.tolist(), h=h, initial_state_prior=initial)
    return cfg


class _Newick:
    """Bounded Newick subset: quoted names, polytomies, explicit edge lengths.

    A rooted interpretation must be supplied by the researcher. Comments,
    embedded annotations, unary nodes and nonzero pre-root stems are rejected.
    Every non-root edge must have a strictly positive finite length.
    """
    def __init__(self, source):
        if not isinstance(source, str) or not source.strip() or len(source) > MAX_TREE_CHARACTERS:
            raise ValueError("tree_newick is required and must contain at most 50,000 characters")
        if "[" in source or "]" in source:
            raise ValueError("Newick comments/annotations are unsupported; supply a plain rooted branch-length tree")
        self.s, self.i, self.nodes = source, 0, 0

    def _space(self):
        while self.i < len(self.s) and self.s[self.i].isspace():
            self.i += 1

    def _label(self):
        self._space()
        if self.i < len(self.s) and self.s[self.i] == "'":
            self.i += 1
            out = ""
            while self.i < len(self.s):
                c = self.s[self.i]
                self.i += 1
                if c == "'":
                    if self.i < len(self.s) and self.s[self.i] == "'":
                        out += "'"
                        self.i += 1
                    else:
                        return out
                else:
                    out += c
            raise ValueError("Unterminated quoted Newick label")
        start = self.i
        while self.i < len(self.s) and self.s[self.i] not in "(),:;" and not self.s[self.i].isspace():
            self.i += 1
        return self.s[start:self.i]

    def _node(self, depth=0):
        self.nodes += 1
        if depth > MAX_TIPS or self.nodes > 2 * MAX_TIPS:
            raise ValueError("Tree exceeds the 200-tip computation limit")
        self._space()
        children = []
        if self.i < len(self.s) and self.s[self.i] == "(":
            self.i += 1
            while True:
                children.append(self._node(depth + 1))
                self._space()
                if self.i >= len(self.s) or self.s[self.i] not in ",)":
                    raise ValueError("Malformed Newick child list")
                end = self.s[self.i]
                self.i += 1
                if end == ")":
                    break
            if len(children) < 2:
                raise ValueError("Unary Newick nodes are unsupported")
        label = self._label()
        if not children and not label:
            raise ValueError("Every Newick tip must have a nonempty label")
        self._space()
        length = None
        if self.i < len(self.s) and self.s[self.i] == ":":
            self.i += 1
            self._space()
            start = self.i
            while self.i < len(self.s) and self.s[self.i] not in ",);" and not self.s[self.i].isspace():
                self.i += 1
            length = _number(self.s[start:self.i], "Newick branch length")
        return {"children": children, "name": label, "length": length}

    def parse(self):
        root = self._node()
        self._space()
        if self.i >= len(self.s) or self.s[self.i] != ";":
            raise ValueError("Newick tree must end in a semicolon")
        self.i += 1
        self._space()
        if self.i != len(self.s):
            raise ValueError("Only one Newick tree may be supplied")
        if not root["children"]:
            raise ValueError("A branching rooted tree is required")
        if root["length"] not in (None, 0):
            raise ValueError("A nonzero pre-root stem is ambiguous; supply lengths relative to the stated root")
        return root


def brownian_covariance(tree_newick, tip_ids):
    """Construct C_ij = shared root-to-MRCA length, in the supplied tip order."""
    names = _sequence(tip_ids, "tip_ids", MAX_TIPS)
    if len(names) < 3 or any(not isinstance(x, str) or not x.strip() for x in names) or len(set(names)) != len(names):
        raise ValueError("tip_ids requires 3 to 200 unique nonempty labels")
    root = _Newick(tree_newick).parse()
    tips = []
    def collect(node):
        if not node["children"]:
            tips.append(node["name"])
        for child in node["children"]:
            collect(child)
    collect(root)
    if len(tips) != len(set(tips)):
        raise ValueError("Duplicate Newick tip labels")
    if set(tips) != set(names):
        raise ValueError("Newick tips and tip_ids must match exactly; no tree tips are silently dropped")
    index = {name: i for i, name in enumerate(names)}
    C = np.zeros((len(names), len(names)))
    def visit(node, isroot=False):
        if not isroot and (node["length"] is None or node["length"] <= 0):
            raise ValueError("Every non-root branch needs an explicit strictly positive length")
        descendants = [index[node["name"]]] if not node["children"] else []
        for child in node["children"]:
            descendants.extend(visit(child))
        if not isroot:
            C[np.ix_(descendants, descendants)] += node["length"]
        return descendants
    visit(root, True)
    if not np.isfinite(C).all():
        raise ValueError("Tree path lengths overflow the supported numeric range")
    eigenvalues = linalg.eigvalsh(C, check_finite=True)
    if eigenvalues[0] <= 1e-12 * max(float(eigenvalues[-1]), np.finfo(float).tiny):
        raise ValueError("Brownian tree covariance must be numerically positive definite; zero or unresolved edges are not repaired")
    return C


def _phylogeny_input(payload, config=None):
    payload = _mapping(payload, "phylogeny payload", PHYLOGENY_KEYS)
    cfg = parameters("bayesian_phylogeny", config)
    ids = list(_sequence(payload.get("tip_ids"), "tip_ids", MAX_TIPS))
    C = brownian_covariance(payload.get("tree_newick"), ids)
    raw = _sequence(payload.get("values"), "values", MAX_TIPS)
    if len(raw) != len(ids):
        raise ValueError("values must match tip_ids; missing traits require an explicitly pruned tree")
    y = np.array([_number(v, "tip trait value") for v in raw])
    if np.max(y) == np.min(y):
        raise ValueError("Reference-prior posterior is improper for a constant trait")
    fac = linalg.cho_factor(C, lower=True)
    ones = np.ones(len(y))
    # Remove the trait origin before the GLS solve. Forming residuals from
    # a rounded absolute mean can change the diffusion rate even when every
    # supplied pairwise difference is exactly representable.
    anchor = float(y[0])
    with np.errstate(over='ignore', invalid='ignore'):
        shifted = y - anchor
    if not np.isfinite(shifted).all():
        raise ValueError('Trait differences exceed numeric range; rescale the trait unit')
    ci1, ciy = linalg.cho_solve(fac, ones), linalg.cho_solve(fac, shifted)
    information = float(ones @ ci1)
    offset = float(ones @ ciy / information)
    mu = anchor + offset
    residual = shifted - offset
    sse = float(residual @ linalg.cho_solve(fac, residual))
    if not math.isfinite(information) or information <= 0 or not math.isfinite(sse) or sse <= 0:
        raise ValueError("Reference-prior posterior is improper for constant traits or nonpositive residual quadratic form")
    return payload, cfg, ids, y, C, mu, information, sse


def validate_phylogeny(payload, config=None):
    """Validate without fitting an alternative tree or changing supplied data."""
    _, cfg, ids, _, C, _, _, _ = _phylogeny_input(payload, config)
    return {"status": "READY", "method_id": "bayesian_phylogeny", "tip_n": len(ids),
            "covariance_positive_definite": True, "covariance_rank": len(ids),
            "root_to_tip_length_range": [float(C.diagonal().min()), float(C.diagonal().max())],
            "parameters": cfg, "tree_inferred": False}


def analyze_phylogeny(payload, config=None):
    source, cfg, ids, y, C, mu, info, sse = _phylogeny_input(payload, config)
    n, tail = len(y), (1 - cfg["credible_mass"]) / 2
    alpha, beta = (n - 1) / 2, sse / 2
    rate = stats.invgamma(a=alpha, scale=beta)
    root_scale = math.sqrt(beta / (alpha * info))
    root = stats.t(df=n - 1, loc=mu, scale=root_scale)
    rate_row = {"parameter": "brownian_rate", "distribution": "inverse_gamma",
                "mean": float(rate.mean()) if alpha > 1 else None, "median": float(rate.median()),
                "mode": beta / (alpha + 1), "lower": float(rate.ppf(tail)),
                "upper": float(rate.isf(tail)), "shape": alpha, "scale": beta,
                "sd": float(rate.std()) if alpha > 2 else None,
                "unit": f"({source.get('trait_unit') or 'trait_unit'})^2/({source.get('branch_length_unit') or 'supplied_branch_unit'})"}
    root_row = {"parameter": "root_location", "distribution": "student_t", "mean": mu,
                "median": mu, "lower": float(root.ppf(tail)), "upper": float(root.isf(tail)),
                "df": n - 1, "student_scale": root_scale,
                "sd": float(root.std()) if n > 3 else None, "unit": source.get("trait_unit") or "unspecified"}
    return {"schema": SCHEMA, "status": "COMPLETE", "method_id": "bayesian_phylogeny",
            "summary": {"tip_n": n, "trait_name": source.get("trait_name") or "continuous_trait",
                        "brownian_rate": rate_row, "root_location": root_row, "residual_quadratic_form": sse},
            "rows": [rate_row, root_row], "tip_rows": [{"tip_id": name, "value": float(value), "root_to_tip_length": float(C[i, i])} for i, (name, value) in enumerate(zip(ids, y))],
            "tree_covariance": C.tolist(), "parameters": cfg,
            "prior": {"family": "Gaussian reference prior", "expression": "p(mu, rate) proportional to 1/rate", "proper": False,
                      "posterior_proper": True, "rate_mean_exists": alpha > 1, "rate_variance_exists": alpha > 2,
                      "origin": "Declared reference prior; no prior learned from the supplied trait"},
            "formulas": copy.deepcopy(PHYLOGENY_FORMULAS),
            "references": copy.deepcopy(REFERENCES[:2]),
            "scope": {"tree_source": "explicit supplied rooted branch-length Newick", "tree_inferred": False,
                      "tree_uncertainty_integrated": False, "rate_is_selection_coefficient": False,
                      "root_location_is_conditional": True, "measurement_error_modelled": False,
                      "biological_interpretation": "Constant Brownian diffusion of one continuous tip trait conditional on this supplied tree and branch units; no divergence dates, selection, ancestral states or causal variant are inferred."},
            "diagnostics": {"covariance_condition_number": float(np.linalg.cond(C)),
                            "root_to_tip_length_range": [float(C.diagonal().min()), float(C.diagonal().max())],
                            "marginal_likelihood": None,
                            "marginal_likelihood_reason": "The reference prior is improper; absolute evidence/Bayes factors are undefined and are not computed."},
            "source_digest": _digest(source, cfg), "provenance": copy.deepcopy(source.get("provenance", {}))}


def wright_fisher_transition(Ne, s, h=.5, *, log=False):
    """P_ij = Binomial(j; 2Ne, selected_frequency(i/(2Ne))).

    Fitnesses of unselected homozygote, heterozygote and selected homozygote
    are 1, 1+h*s and 1+s. h=.5 is a declared additive-fitness convention.
    Boundary states are absorbing because mutation and migration are absent.
    """
    Ne = _integer(Ne, "Ne", 1, MAX_NE)
    s, h = _number(s, "s"), _number(h, "h")
    if s <= -1 or not 0 <= h <= 1:
        raise ValueError("Require s > -1 and h in [0,1] for positive genotype fitnesses")
    copies = 2 * Ne
    counts = np.arange(copies + 1)
    p = counts[1:-1] / copies
    q = (copies - counts[1:-1]) / copies
    # Sum the two alleles' fitness-weighted gamete contributions separately.
    # Computing 1 - selected_frequency loses a viable allele near fixation.
    heterozygote = (1 - h) + h * (1 + s) if s < 0 else 1 + h * s
    log_p, log_q = np.log(p), np.log(q)
    selected = log_p + np.logaddexp(log_p + math.log1p(s), log_q + math.log(heterozygote))
    other = log_q + np.logaddexp(log_p + math.log(heterozygote), log_q)
    log_selected = -np.logaddexp(0., other - selected)
    log_other = -np.logaddexp(0., selected - other)
    comb = special.gammaln(copies + 1) - special.gammaln(counts + 1) - special.gammaln(copies - counts + 1)
    logP = np.full((copies + 1, copies + 1), -np.inf)
    logP[0, 0] = logP[-1, -1] = 0.
    logP[1:-1] = comb + log_selected[:, None] * counts + log_other[:, None] * (copies - counts)
    log_mass = special.logsumexp(logP, axis=1, keepdims=True)
    if np.isnan(logP).any() or not np.isfinite(log_mass).all() or np.max(np.abs(log_mass)) > 1e-10:
        raise ArithmeticError("Wright--Fisher transition rows failed normalization")
    logP -= log_mass
    return logP if log else np.exp(logP)


def _selection_input(payload, config=None):
    source = _mapping(payload, "selection payload", SELECTION_KEYS)
    cfg = parameters("bayesian_selection", config)
    if "Ne" not in source:
        raise ValueError("Ne is required: provide an effective number of diploid individuals; it is not inferred from sample size")
    Ne = _integer(source["Ne"], "Ne", 1, MAX_NE)
    if _integer(source.get("ploidy", 2), "ploidy", 2, 2) != 2:
        raise ValueError("Only the diploid model is supported")
    if source.get("sample_unit", "allele_copies") != "allele_copies":
        raise ValueError("sample_sizes must count allele copies, not diploid individuals or read-depth fractions")
    times = [_integer(v, "generation", 0, 1_000_000_000) for v in _sequence(source.get("generations"), "generations", MAX_TIMEPOINTS)]
    counts = [_integer(v, "allele count", 0, 1_000_000) for v in _sequence(source.get("allele_counts"), "allele_counts", MAX_TIMEPOINTS)]
    sizes = [_integer(v, "sample size in allele copies", 0, 1_000_000) for v in _sequence(source.get("sample_sizes"), "sample_sizes", MAX_TIMEPOINTS)]
    if not len(times) == len(counts) == len(sizes):
        raise ValueError("generations, allele_counts and sample_sizes must have equal length")
    if any(b <= a for a, b in zip(times[:-1], times[1:])):
        raise ValueError("generations must be strictly increasing integers")
    if any(k > n for k, n in zip(counts, sizes)):
        raise ValueError("Each allele count must be between zero and its number of sampled allele copies")
    span = times[-1] - times[0]
    work = len(cfg["s_grid"]) * (2 * Ne + 1) ** 2 * max(1, span)
    if span > MAX_GENERATION_SPAN or work > MAX_SELECTION_WORK:
        raise ValueError("Exact Wright--Fisher inference exceeds the generation/work budget; use a smaller declared Ne, grid or temporal span, or a separately validated large-population method")
    initial = cfg["initial_state_prior"]
    if isinstance(initial, str):
        initial = np.ones(2 * Ne + 1) / (2 * Ne + 1)
    else:
        initial = np.asarray(initial, float)
        if len(initial) != 2 * Ne + 1 or np.any(initial < 0) or not np.any(initial > 0):
            raise ValueError("initial_state_prior must have 2*Ne+1 nonnegative entries and positive total mass")
        initial = initial / initial.max()
        initial = initial / initial.sum()
    return source, cfg, Ne, times, counts, sizes, initial, work


def validate_selection(payload, config=None):
    _, cfg, Ne, times, _, sizes, _, work = _selection_input(payload, config)
    return {"status": "READY", "method_id": "bayesian_selection", "timepoint_n": len(times),
            "sampled_allele_copies": int(sum(sizes)), "state_n": 2 * Ne + 1,
            "generation_span": times[-1] - times[0], "work_bound": work,
            "parameters": cfg, "Ne_fixed_by_user": Ne}


def _temporal_loglik(P, times, counts, sizes, initial, *, log_transition=False):
    """Finite-state forward likelihood, retaining rare supported latent paths.

    An emission-only offset can be attained at an unreachable state and erase
    every reachable emission. Normalize the combined state/emission log mass.
    Log transitions also retain represented finite log-probabilities whose
    probability-valued form would underflow before subsequent observations.
    """
    with np.errstate(divide='ignore'):
        log_state = np.log(initial)
        logP = P if log_transition else np.log(P)
    freqs = np.arange(len(initial)) / (len(initial) - 1)
    loglik = 0.
    for t, (k, n) in enumerate(zip(counts, sizes)):
        if t:
            # Log-semiring equivalent of state @ P**gap; no path pruning or
            # cubic matrix-power materialization is used.
            for _ in range(times[t] - times[t - 1]):
                log_state = special.logsumexp(log_state[:, None]+logP, axis=0)
        log_emission = stats.binom.logpmf(k, n, freqs)
        combined = log_state+log_emission
        log_mass = float(special.logsumexp(combined))
        if log_mass == -math.inf:
            return -math.inf
        if not math.isfinite(log_mass):
            raise ArithmeticError('Wright--Fisher forward likelihood is outside numerical support')
        log_state = combined-log_mass
        loglik += log_mass
    return loglik


def _grid_posterior(grid, loglik, prior, credible_mass):
    supported = (prior > 0) & np.isfinite(loglik)
    if not np.any(supported):
        raise ValueError("Observed counts have zero probability under this initial-state/model/prior combination")
    anchor = float(np.max(loglik[supported]))
    with np.errstate(divide="ignore"):
        relative = (loglik - anchor) + np.log(prior)
    log_total = float(special.logsumexp(relative))
    evidence = anchor + log_total
    log_weights = relative - log_total
    weights = np.exp(log_weights)
    weights /= weights.sum()
    cdf, tail = np.cumsum(weights), (1 - credible_mass) / 2
    def quantile(p):
        return float(grid[min(int(np.searchsorted(cdf, p, side="left")), len(grid) - 1)])
    # Center near the posterior mass. Square after incorporating the weights
    # via hypot, so representable SDs survive even if the variance overflows.
    origin = float(grid[np.argmax(weights)])
    offsets = grid - origin
    tiny = np.finfo(float).tiny
    def weighted_term(value, log_weight, weight):
        if value == 0 or not math.isfinite(log_weight):
            return 0.
        if weight >= tiny:
            return value * weight
        return math.copysign(math.exp(math.log(abs(value)) + log_weight), value)
    shift = math.fsum(weighted_term(value, lw, w) for value, lw, w in zip(offsets, log_weights, weights))
    mean = origin + shift
    if mean < grid[0] or mean > grid[-1]:
        mean = float(np.clip(mean, grid[0], grid[-1]))
    sd = math.hypot(*(weighted_term(value - shift, lw / 2, math.exp(lw / 2))
                      for value, lw in zip(offsets, log_weights)))
    low, high = quantile(tail), quantile(1 - tail)
    summary = {"mean": mean, "median": quantile(.5), "mode": float(grid[np.argmax(weights)]),
               "lower": low, "upper": high, "sd": sd,
               "prob_positive": float(weights[grid > 0].sum()), "prob_zero": float(weights[grid == 0].sum()),
               "prob_negative": float(weights[grid < 0].sum()), "log_marginal_likelihood": evidence,
               "posterior_endpoint_mass": float(weights[0] + weights[-1]),
               "credible_interval_touches_grid_boundary": bool(low == grid[0] or high == grid[-1]),
               "posterior_mode_on_grid_boundary": bool(np.argmax(weights) in (0, len(grid) - 1))}
    return weights, summary


def analyze_selection(payload, config=None):
    source, cfg, Ne, times, counts, sizes, initial, work = _selection_input(payload, config)
    grid, prior = np.array(cfg["s_grid"]), np.array(cfg["s_prior_weights"])
    ll = np.array([_temporal_loglik(wright_fisher_transition(Ne, s, cfg["h"], log=True), times, counts, sizes, initial, log_transition=True) for s in grid])
    weights, summary = _grid_posterior(grid, ll, prior, cfg["credible_mass"])
    uniform = np.ones(len(grid)) / len(grid)
    # Relative Gaussian log-prior at the grid point nearest neutrality.
    # Factoring x²-y² avoids overflow and subtraction of nearly equal squares.
    span = grid[-1] - grid[0]
    nearest = grid[np.argmin(np.abs(grid))]
    log_centered = -8 * ((grid - nearest) / span) * ((grid / span) + nearest / span)
    centered = np.exp(log_centered - special.logsumexp(log_centered))
    sensitivity = []
    for name, alternative in (("uniform_mass_on_supplied_grid", uniform), ("neutral_centered_normal_weights_on_same_grid", centered)):
        _, alternate = _grid_posterior(grid, ll, alternative, cfg["credible_mass"])
        sensitivity.append({"prior": name, "prior_weights": alternative.tolist(), **alternate,
                            "mean_difference_from_primary": alternate["mean"] - summary["mean"]})
    scaled_mean = 2 * Ne * summary["mean"]
    summary.update(parameter="selection_coefficient_s", Ne_fixed=Ne, h_fixed=cfg["h"],
                   mean_2Ne_s=scaled_mean if math.isfinite(scaled_mean) else None,
                   unit="relative_selected_homozygote_fitness_increment_per_generation")
    if not math.isfinite(scaled_mean):
        summary["mean_2Ne_s_log_abs"] = math.log(abs(summary["mean"])) + math.log(2 * Ne)
        summary["mean_2Ne_s_reason"] = "exceeds_binary64_range"
    flags = []
    if summary["credible_interval_touches_grid_boundary"]:
        flags.append("credible_interval_touches_declared_s_grid_boundary; expand_grid_and_repeat_prior_sensitivity")
    if summary["posterior_mode_on_grid_boundary"]:
        flags.append("posterior_mode_on_declared_s_grid_boundary")
    if len(times) == 1 or sum(sizes) == 0:
        flags.append("no_temporal_selection_information; posterior_equals_declared_s_prior")
    return {"schema": SCHEMA, "status": "COMPLETE", "method_id": "bayesian_selection", "summary": summary,
            "rows": [{"s": float(s), "prior_probability": float(p), "posterior_probability": float(w),
                      "log_likelihood": float(v) if np.isfinite(v) else None} for s, p, w, v in zip(grid, prior, weights, ll)],
            "observation_rows": [{"generation": t, "allele_count": k, "sampled_allele_copies": n,
                                  "observed_frequency": k / n if n else None} for t, k, n in zip(times, counts, sizes)],
            "parameters": {**cfg, "Ne": Ne, "ploidy": 2, "sample_unit": "allele_copies",
                           "initial_state_prior_normalized": initial.tolist(),
                           "default_roles": {"s_grid": "Declared discrete prior support, not a biological constant or a fitted interval", "h": "Fixed dominance convention; .5 means additive genotype fitness, not inferred dominance", "Ne": "User-supplied effective number of diploid individuals; not sample size"}},
            "prior_sensitivity": sensitivity,
            "formulas": copy.deepcopy(SELECTION_FORMULAS),
            "references": copy.deepcopy(REFERENCES[2:]),
            "diagnostics": {"flags": flags, "grid_n": len(grid), "state_n": 2 * Ne + 1,
                            "generation_span": times[-1] - times[0], "work_bound": work,
                            "computation": "Log-domain finite-state forward likelihood and transition propagation; log-sum-exp integration over a proper discrete s prior; no latent-path pruning",
                            "prior_likelihood_update_performed": True, "diffusion_approximation": False},
            "scope": {"constant_Ne": True, "constant_s": True, "random_mating": True,
                      "single_biallelic_locus": True, "mutation": False, "migration": False,
                      "Ne_uncertainty_integrated": False, "h_uncertainty_integrated": False,
                      "observation_model": "Independent binomial sampling of allele copies conditional on latent population frequency; finite-census sampling without replacement and sequencing overdispersion are not modelled",
                      "biological_interpretation": "Selection posterior conditional on supplied effective population size, dominance, temporal generations, initial-state distribution and grid prior. It does not establish selection from a cross-sectional carrier panel, identify a causal gene, or infer demography."},
            "source_digest": _digest(source, cfg), "provenance": copy.deepcopy(source.get("provenance", {}))}


def example(method_id):
    """Small synthetic inputs; these examples do not use any private study."""
    if method_id == "bayesian_phylogeny":
        return {"payload": {"tree_newick": "((tip_a:1,tip_b:1):1,(tip_c:1,tip_d:1):1);",
                            "tip_ids": ["tip_a", "tip_b", "tip_c", "tip_d"], "values": [1., 1.7, 2.1, 1.3],
                            "trait_name": "synthetic_continuous_trait", "trait_unit": "arbitrary_trait_units",
                            "branch_length_unit": "arbitrary_branch_units", "provenance": {"source": "synthetic_example"}},
                "config": {"method": method_id, "credible_mass": .95}, "synthetic": True}
    if method_id == "bayesian_selection":
        return {"payload": {"generations": [0, 2, 5], "allele_counts": [7, 10, 14], "sample_sizes": [30, 30, 30],
                            "Ne": 20, "ploidy": 2, "sample_unit": "allele_copies", "allele_name": "synthetic_allele_A",
                            "provenance": {"source": "synthetic_example; illustrative counts, not a fitted biological history"}},
                "config": {"method": method_id, "s_grid": np.linspace(-.2, .2, 101).tolist(), "h": .5,
                           "initial_state_prior": "uniform", "credible_mass": .95}, "synthetic": True}
    raise ValueError("Unknown Bayesian evolution method")

"""Mixed linear model for the two-table GWAS entry (WP-18, architecture review section 1).

Model, for one phenotype:   y = X b + g beta + u + e,   u ~ N(0, sigma_g^2 K0),   e ~ N(0, sigma_e^2 I)

Kinship (VanRaden 2008, method 1; doi:10.3168/jds.2007-0980):
    Z = M - P p,   K = Z Z^T / (P sum_j p_j (1 - p_j)),   K0 = K / (tr K / n)
    M: n x m genotype dosages on [0, P]; p_j: allele frequency; P: ploidy. Missing cells take the
    marker mean, so they contribute 0 to Z.

Variance ratio h = sigma_g^2 / (sigma_g^2 + sigma_e^2), estimated once per phenotype by REML under
the null (no marker) and then held fixed for every marker (EMMAX, Kang et al. 2010,
doi:10.1038/ng.548; P3D, Zhang et al. 2010, doi:10.1038/ng.546).

Computation: with K0 = U S U^T (one eigendecomposition), V = h K0 + (1 - h) I = U diag(d) U^T with
d = h s + 1 - h. The transform T = diag(d^-1/2) U^T gives T^T T = V^-1, so generalised least squares
for each marker is ordinary least squares on (T y, T X, T g). Frisch-Waugh-Lovell then gives the
marker's beta, standard error and t test with n - q - 1 degrees of freedom.

Cost: the rotation of each marker block is one n x n product (T @ G), so a marker costs O(n^2)
in arithmetic. The per-marker regression after rotation is O(n q).

Missing genotypes: the rotation needs every marker on the same samples, so a missing cell takes the
marker's mean over the phenotype's cohort. The number of cells filled is recorded per marker and per
phenotype (never silent).

Not implemented: leave-one-chromosome-out kinship (LOCO) and any model beyond one random polygenic term.
"""
from __future__ import annotations

import math

import numpy as np


def _minimize_scalar(*args, **kwargs):
    """scipy.optimize is imported when a variance ratio is first estimated, not when the engine starts."""
    from scipy import optimize
    return optimize.minimize_scalar(*args, **kwargs)


def _t_sf(t, df):
    """Student t survival function; scipy.stats is imported on first use (see _minimize_scalar)."""
    from scipy import stats
    return stats.t.sf(t, df)

H_GRID = np.linspace(0.0, 0.999, 1000)   # the search for h; 0.999 keeps V invertible when K0 has a zero eigenvalue
REFERENCES = {
    'vanraden2008': 'VanRaden PM (2008) Efficient methods to compute genomic predictions. J Dairy Sci 91:4414-4423. doi:10.3168/jds.2007-0980',
    'kang2010': 'Kang HM et al. (2010) Variance component model to account for sample structure in genome-wide association studies. Nat Genet 42:348-354. doi:10.1038/ng.548',
    'zhang2010': 'Zhang Z et al. (2010) Mixed linear model approach adapted for genome-wide association studies. Nat Genet 42:355-360. doi:10.1038/ng.546',
    'yu2006': 'Yu J et al. (2006) A unified mixed-model method for association mapping that accounts for multiple levels of relatedness. Nat Genet 38:203-208. doi:10.1038/ng1702',
}


def vanraden_kinship(read_block, n_samples, n_markers, ploidy, missing_max, block=1024):
    """VanRaden method-1 kinship K (n x n) and a receipt.

    read_block(start, end) returns the n_samples x (end - start) dosage block with NaN for missing cells.
    Two passes: the first gives allele frequencies and missing rates, the second accumulates Z Z^T.
    Markers used: missing rate <= missing_max and 0 < p < 1 (monomorphic markers add nothing to Z).
    """
    observed = np.zeros(n_markers)
    total = np.zeros(n_markers)
    for start in range(0, n_markers, block):
        end = min(start + block, n_markers)
        g = read_block(start, end)
        finite = np.isfinite(g)
        observed[start:end] = finite.sum(axis=0)
        total[start:end] = np.where(finite, g, 0.0).sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        p = np.where(observed > 0, total / (ploidy * observed), np.nan)
    missing = 1.0 - observed / n_samples
    used = (missing <= missing_max) & np.isfinite(p) & (p > 0) & (p < 1)
    denominator = float(ploidy * np.sum(p[used] * (1.0 - p[used])))
    if not used.any() or denominator <= 0:
        raise ValueError('The kinship matrix needs polymorphic markers that pass the missing-rate limit.')
    K = np.zeros((n_samples, n_samples))
    filled_cells = 0
    for start in range(0, n_markers, block):
        end = min(start + block, n_markers)
        cols = used[start:end]
        if not cols.any():
            continue
        g = read_block(start, end)[:, cols]
        pj = p[start:end][cols]
        finite = np.isfinite(g)
        filled_cells += int((~finite).sum())
        z = np.where(finite, g, ploidy * pj[None, :]) - ploidy * pj[None, :]
        K += z @ z.T
    K /= denominator
    return K, {'markers_used': int(used.sum()), 'markers_available': int(n_markers),
               'denominator': denominator, 'filled_cells_for_kinship': filled_cells,
               'method': 'VanRaden 2008 method 1: Z = M - P p; K = Z Z^T / (P sum p(1-p))'}


def normalise_kinship(K):
    """K0 = K / (tr K / n): mean diagonal of 1, so h has the same meaning across samples and studies."""
    n = K.shape[0]
    mean_diagonal = float(np.trace(K)) / n
    if not mean_diagonal > 0:
        raise ValueError('The kinship matrix has no variance to normalise.')
    return K / mean_diagonal


def _profile_loglik(h, s, yr, xr):
    """Restricted log likelihood with sigma_e^2 profiled out, for V = h K0 + (1 - h) I (constants dropped)."""
    d = h * s + (1.0 - h)
    if np.any(d <= 0):
        return -math.inf
    w = 1.0 / d
    n, q = xr.shape
    xtwx = xr.T @ (xr * w[:, None])
    xtwy = xr.T @ (w * yr)
    sign, logdet = np.linalg.slogdet(xtwx)
    if sign <= 0:
        return -math.inf
    try:
        coef = np.linalg.solve(xtwx, xtwy)
    except np.linalg.LinAlgError:
        return -math.inf
    ypy = float(np.sum(w * yr * yr) - xtwy @ coef)   # y' P y in the rotated space
    if not ypy > 0 or n - q <= 0:
        return -math.inf
    return -0.5 * ((n - q) * math.log(ypy / (n - q)) + float(np.sum(np.log(d))) + logdet)


def estimate_h(y, X, K0, eig=None):
    """REML estimate of h under the null (no marker), by a grid search refined with a bounded optimiser.

    Returns a dict with h, the restricted log likelihood, whether h is on a boundary (0 or the upper limit),
    and the grid value used as the starting point. h = 0 is returned exactly when it is the maximum.
    """
    s, U = eig if eig is not None else np.linalg.eigh(K0)
    s = np.clip(s, 0.0, None)
    yr = U.T @ y
    xr = U.T @ X
    values = np.array([_profile_loglik(h, s, yr, xr) for h in H_GRID])
    best = int(np.argmax(values))
    lo = H_GRID[max(best - 1, 0)]
    hi = H_GRID[min(best + 1, len(H_GRID) - 1)]
    refined = _minimize_scalar(lambda h: -_profile_loglik(h, s, yr, xr), bounds=(lo, hi),
                                       method='bounded', options={'xatol': 1e-10})
    candidates = [(float(H_GRID[best]), float(values[best])), (float(refined.x), float(-refined.fun))]
    h_hat, ll = max(candidates, key=lambda c: c[1])
    boundary = h_hat <= 1e-9 or h_hat >= H_GRID[-1] - 1e-9
    if h_hat <= 1e-9:
        h_hat = 0.0
    return {'h': h_hat, 'loglik': ll, 'boundary': bool(boundary), 'grid_start': float(H_GRID[best]),
            'method': 'REML under the null, grid over [0, 0.999] refined by bounded search; estimated once and fixed'}


class MixedContext:
    """Rotated data for one phenotype and one fixed h: transform T, the orthonormal basis Q of T X, and y's residual."""

    def __init__(self, y, X, K0, h, eig=None):
        s, U = eig if eig is not None else np.linalg.eigh(K0)
        d = np.clip(h * np.clip(s, 0.0, None) + (1.0 - h), 1e-12, None)
        self.n, self.q = X.shape
        self.h = float(h)
        self.transform = (U / np.sqrt(d)[None, :]).T          # T with T^T T = V^-1
        yt = self.transform @ y
        xt = self.transform @ X
        Q, R = np.linalg.qr(xt)
        if np.min(np.abs(np.diag(R))) <= 1e-10 * max(1.0, np.max(np.abs(R))):
            raise ValueError('The covariates are collinear after the kinship transform; remove a covariate.')
        self.Q = Q
        self.y_perp = yt - Q @ (Q.T @ yt)
        self.df = self.n - self.q - 1
        if self.df <= 0:
            raise ValueError('Too few samples for the covariates and the marker.')
        self.yy = float(self.y_perp @ self.y_perp)


def scan_mixed_block(g_block, ctx, *, ploidy, encoding, maf_min, missing_max, mac_min):
    """Per-marker GLS (through the rotation) for one block of dosages with NaN for missing cells.

    Returns arrays keyed like the GLM scan: n, maf, missing_rate, mac, beta, se, t, p_value, status, and
    filled (cells replaced by the marker mean). A marker not meeting the QC limits is qc_excluded.
    """
    n, m = g_block.shape
    finite = np.isfinite(g_block)
    observed = finite.sum(axis=0)
    total = np.where(finite, g_block, 0.0).sum(axis=0)
    upper = 1 if encoding == 'binary' else ploidy
    with np.errstate(divide='ignore', invalid='ignore'):
        freq = np.where(observed > 0, total / (upper * observed), np.nan)
    maf = np.minimum(freq, 1 - freq)
    counted = total
    mac = np.where(observed > 0, np.minimum(counted, upper * observed - counted), np.nan)
    missing = 1.0 - observed / n
    eligible = (missing <= missing_max) & (maf >= maf_min) & (mac >= mac_min - 1e-9 * upper * np.maximum(observed, 1))
    out = {'n': observed.astype(int), 'maf': maf, 'missing_rate': missing, 'mac': mac,
           'beta': np.full(m, np.nan), 'se': np.full(m, np.nan), 't': np.full(m, np.nan), 'p_value': np.full(m, np.nan),
           'status': np.full(m, 'not_estimable', dtype=object), 'filled': np.zeros(m, dtype=int)}
    out['status'][~eligible] = 'qc_excluded'
    cols = np.flatnonzero(eligible)
    if cols.size == 0:
        return out
    block = g_block[:, cols]
    fill = np.where(np.isfinite(block), block, freq[cols][None, :] * upper)
    out['filled'][cols] = (~np.isfinite(block)).sum(axis=0)
    gt = ctx.transform @ fill
    gq = gt - ctx.Q @ (ctx.Q.T @ gt)
    gg = np.sum(gq * gq, axis=0)
    usable = gg > 1e-12 * max(1.0, float(np.max(gg)) if gg.size else 1.0)
    gy = gq.T @ ctx.y_perp
    beta = np.divide(gy, gg, out=np.full(cols.size, np.nan), where=usable)
    resid = ctx.y_perp[:, None] - gq * beta[None, :]
    rss = np.sum(resid * resid, axis=0)
    sigma2 = rss / ctx.df
    se = np.sqrt(np.divide(sigma2, gg, out=np.full(cols.size, np.nan), where=usable))
    usable &= np.isfinite(se) & (se > 0)
    t = np.divide(beta, se, out=np.full(cols.size, np.nan), where=usable)
    p = 2.0 * _t_sf(np.abs(t), ctx.df)
    out['beta'][cols] = np.where(usable, beta, np.nan)
    out['se'][cols] = np.where(usable, se, np.nan)
    out['t'][cols] = np.where(usable, t, np.nan)
    out['p_value'][cols] = np.where(usable, p, np.nan)
    out['status'][cols[usable]] = 'tested'
    return out

"""
cge_core.py  --  correlated gene expression (CGE) vs distance: building blocks.

Sections: 1. parcel x gene matrix -> CGE matrix; 2. decay models and their fit; 3. bootstrap weights, jackknife
and binning; 4. k-means parcellation on all voxel coordinates (n_init=5); 5. anatomy-separated parcellation.

Everything here is numpy/scipy only (no torch / pw / slurm), so it runs anywhere.

Model fitted:

    CGE(d) = A * exp(-d / lambda) + f0          (multiplicative amplitude A, offset f0)

i.e. scipy `A*np.exp(-n*x)+f` with lambda = 1/n.

Conventions shared by the functions:
  * gene x parcel matrix `G`: rows = genes, columns = parcels; values = summed ISH signal of the parcel.
    `vol` = voxel count of each parcel, so G / vol = mean signal per voxel. cge_matrix works on the transposed
    table (parcels x genes).
  * CGE matrix `C`: parcels x parcels, symmetric. C[p, q] = Pearson correlation between the profiles of parcels p and q
    across genes (or across PCA features, see cge_matrix); corr='spearman' ranks the values first.
  * distances: Euclidean distance between parcel centroids, in the unit of the coordinates that are passed. The callers
    pass world coordinates in mm (centroid in voxel indices x the 3x3 part of the atlas affine; 0.1 mm voxels), so d and
    the length parameters (lambda, sigma) are in mm.
  * pairs: every parcel pair once (lower triangle, no diagonal), as 1D arrays d and c with the parcel indices (I, J).
  * fits: least squares over pairs; `w` = weight of each pair (None = all 1; the bootstraps pass multiplicities).
    fit_model returns a dict with a (= A), theta (= lambda for the exponential forms), b (= f0), sse, n, k and f (the
    fitted curve as a function of d).
  * parcellations: integer label volumes, 0 = background (or dropped region), parcels 1..K. k-means works on voxel
    indices (N x 3).

Imported as `cg` by CGE_vs_distance.ipynb, CGE_connectivity_sensitivity.ipynb, make_anat_parcellations (.py / .ipynb),
lau_replication_voxels (.py / .ipynb), make_figures.py, make_figures_print_layout.py and make_model_figures.py.
"""
import numpy as np
from scipy.optimize import minimize_scalar, least_squares
from scipy.stats import rankdata

# --------------------------------------------------------------------------------------------
# 1. parcel x gene matrix  ->  parcel x parcel CGE matrix
# --------------------------------------------------------------------------------------------

def gene_exclusion_mask(paths, exclude_file=None):
    """Boolean mask over the gene list (rows of every genemat file, order of
    postprocessing/202402_done_genes.txt): True = stack EXCLUDED from the CGE.
    Default list: cge_gene_exclusions_onestack.txt next to this file (one stack per gene: the 9 non-preferred
    stacks of the genes imaged in two marmosets). Environment variable CGE_GENE_EXCLUDE overrides the file;
    CGE_GENE_EXCLUDE=none excludes nothing (all 237 stacks are used)."""
    import os
    f = exclude_file or os.environ.get('CGE_GENE_EXCLUDE') or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                          'cge_gene_exclusions_onestack.txt')
    if str(f).lower() == 'none':
        return np.zeros(len(paths), bool)
    ex = {l.split('#')[0].strip().rstrip('/') for l in open(f)} - {''}
    norm = [p.strip().rstrip('/') for p in paths]
    missing = ex - set(norm)
    assert not missing, f'{f}: excluded stacks not in the gene list: {sorted(missing)}'
    return np.array([p in ex for p in norm])


def gene_parcel_matrix(g1, g2=None, min_max=10):
    """g1/g2: (genes, parcels) summed intensity per parcel for each hemisphere (genemat1/2 files,
    shape (genes,1,parcels) is accepted). Returns G=(g1+g2)/2 with empty genes/parcels removed,
    plus the boolean masks used (a gene or parcel whose max is <= min_max is empty)."""
    g1 = np.asarray(g1, float).reshape(g1.shape[0], -1)
    G = g1 if g2 is None else (g1 + np.asarray(g2, float).reshape(g1.shape[0], -1)) / 2
    keep_g = G.max(1) > min_max
    keep_p = G.max(0) > min_max
    return G[keep_g][:, keep_p], keep_g, keep_p


def scaled_robust_sigmoid(x, axis=0):
    """Fulcher et al. scaled robust sigmoid, applied along `axis`, rescaled to [0,1]."""
    med = np.median(x, axis=axis, keepdims=True)
    q1, q3 = np.percentile(x, [25, 75], axis=axis, keepdims=True)
    iqr = (q3 - q1) / 1.35
    iqr[iqr == 0] = 1.0
    y = 1.0 / (1.0 + np.exp(-(x - med) / iqr))
    lo, hi = y.min(axis=axis, keepdims=True), y.max(axis=axis, keepdims=True)
    return (y - lo) / np.where(hi - lo == 0, 1, hi - lo)


def pca_scores(X, var=0.95, k=None, signs=None):
    """Same as sklearn (>=1.5) PCA(n_components=var, svd_solver='full').fit_transform(X):
    columns (genes) centred across rows (parcels), SVD, keep the smallest k explaining >= var.

    Sign convention: sklearn's svd_flip(u_based_decision=False) -- each component's loading vector
    is flipped so that its largest-|value| entry is positive. The SIGN OF A PRINCIPAL COMPONENT IS
    ARBITRARY. `signs` (array of +-1, length k) applies extra flips; used to show that a
    Pearson correlation across PC scores (feature='scores') depends on these arbitrary signs."""
    Xc = X - X.mean(0, keepdims=True)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    sg = np.sign(Vt[np.arange(len(s)), np.argmax(np.abs(Vt), axis=1)])
    sg[sg == 0] = 1
    U, Vt = U * sg, Vt * sg[:, None]
    ev = s ** 2 / (X.shape[0] - 1)
    if k is None:
        ratio = np.cumsum(ev) / ev.sum()
        k = int(np.searchsorted(ratio, var, side='left') + 1) if var < 1 else len(s)
    S = U[:, :k] * s[:k]
    Vk = Vt[:k]
    if signs is not None:
        S, Vk = S * signs[None, :], Vk * signs[:, None]
    return S, Vk, k, ev


def cge_matrix(G, vol, norm='parcel_z', pca_var=0.95, pca_k=None, corr='pearson',
               feature='recon', scale_n_minus_1=False, signs=None):
    """
    G   : (genes, parcels) summed expression per parcel
    vol : (parcels,) voxel count per parcel  -> G/vol = mean expression per parcel

    norm:
      'parcel_z'  each parcel's gene profile z-scored across genes; genes NOT rescaled
      'gene_z'    each gene z-scored across parcels (all genes weigh equally), then parcel_z
      'srs'       scaled robust sigmoid per gene across parcels (Fulcher/Lau), then parcel_z
      'gene_center' each gene centred across parcels (no scaling), then parcel_z
      'srs_lau'   as 'srs' but genes with IQR = 0 are dropped, exactly as the Lau et al. 2021 code
                  (parcel_z afterwards does not change a Pearson correlation across genes)
    pca_var / pca_k : variance kept (None & pca_k None -> no PCA, correlate gene profiles directly)
    feature:
      'scores'    Pearson correlation of two parcels across their k PC scores.
                  NOT invariant to the arbitrary sign of each PC (the per-parcel mean over components
                  changes when a component is flipped), so CGE and lambda depend on the SVD sign rule.
      'cosine'    uncentred cosine similarity of PC scores: sign-invariant, = Pearson on genes when
                  k = all components (because genes were centred before PCA).
      'recon'     Pearson correlation across genes of the rank-k PCA reconstruction of the
                  gene-centred data (PCA used only as denoising). Sign-invariant.
    With pca_var=None and pca_k=None no PCA is done: parcels are correlated across genes directly.
    NOTE gene centring: PCA centres every gene across parcels, so all PCA variants compare profiles
    of deviations from the mean gene profile. Without PCA, use norm='gene_z' or 'srs' (Fulcher/Lau
    practice); with norm='parcel_z' and no PCA the gene means dominate and every pair of parcels looks
    alike (CGE offset ~0.75).
    corr: 'pearson' | 'spearman'
    scale_n_minus_1: True divides by (k-1) after a population (ddof=0) z-score (k = number of features
                  correlated), so every CGE value is larger by k/(k-1) (53/52 = 1.019 for k = 53).
                  Affects A and f0 by that factor, NOT lambda.
    Returns C (parcels x parcels) and the number of PCs used.
    """
    X = (G / vol[None, :]).T.astype(np.float64)                 # parcels x genes
    if norm == 'gene_z':
        # Critical QC: a spatially constant gene cannot be Z-scored across parcels.
        # The *dataset loader* removes such genes and records their identities;
        # this check also catches constant genes introduced by later subsetting.
        gene_sd = X.std(0, ddof=1)
        invalid = ~np.isfinite(gene_sd) | (gene_sd <= 0)
        if invalid.any():
            raise ValueError(f'{int(invalid.sum())} spatially constant or invalid genes in gene_z CGE; '
                             'filter these genes after parcel selection before calling cge_matrix')
        X = (X - X.mean(0, keepdims=True)) / gene_sd[None, :]
    elif norm == 'gene_center':                                  # centre each gene, no scaling
        X = X - X.mean(0, keepdims=True)
    elif norm == 'srs':
        X = scaled_robust_sigmoid(X, axis=0)
    elif norm == 'srs_lau':                                      # exactly as DevelopingMouse:
        q1, q3 = np.percentile(X, [25, 75], axis=0)              # genes with IQR = 0 are dropped (MATLAB -> NaN)
        X = scaled_robust_sigmoid(X[:, (q3 - q1) > 0], axis=0)
    X = (X - X.mean(1, keepdims=True)) / X.std(1, ddof=1, keepdims=True)   # parcel_z (always)

    k = None
    if pca_var is None and pca_k is None:
        F = X
    else:
        S, Vt, k, _ = pca_scores(X, var=pca_var if pca_var is not None else 1.0, k=pca_k, signs=signs)
        if feature == 'cosine':
            Nn = S / np.linalg.norm(S, axis=1, keepdims=True)
            return Nn @ Nn.T, k
        F = S if feature == 'scores' else S @ Vt      # recon: gene-centred rank-k reconstruction
    if corr == 'spearman':
        # tied values get their average rank, as in the definition of Spearman's rho.
        # Ties arise in bootstrap draws that repeat a marmoset (its genes appear twice in a row of F).
        F = rankdata(F, axis=1, method='average')
    Z = (F - F.mean(1, keepdims=True)) / F.std(1, keepdims=True)    # ddof=0
    n = F.shape[1]
    C = Z @ Z.T / ((n - 1) if scale_n_minus_1 else n)
    return C, k


def centroid_distances(com_world):
    """Euclidean distance between every two parcel centroids. com_world: (parcels, 3) coordinates (the callers pass
    mm). Returns a (parcels, parcels) matrix in the same unit."""
    return np.linalg.norm(com_world[:, None, :] - com_world[None, :, :], axis=2)


def pairs(C, D, which='all', dmin=None, dmax=None):
    """lower-triangle pairs. which='positive' keeps only the pairs with CGE > 0.
    C, D: (parcels, parcels) CGE and distance matrices; dmin / dmax keep the pairs with dmin <= d <= dmax.
    Returns d, c (1D, one value per kept pair) and (I, J), the row and column parcel index of each pair."""
    il = np.tril_indices(len(D), -1)
    c, d = C[il], D[il]
    m = np.ones_like(c, bool)
    if which == 'positive':
        m &= c > 0
    if dmin is not None:
        m &= d >= dmin
    if dmax is not None:
        m &= d <= dmax
    return d[m], c[m], (il[0][m], il[1][m])


# --------------------------------------------------------------------------------------------
# 2. models CGE(d) and a global (profiled) least-squares fit
# --------------------------------------------------------------------------------------------
# For every model with one nonlinear parameter theta, CGE = a*phi(d;theta) [+ b] is linear in (a,b),
# so (a,b) are solved exactly for each theta and SSE(theta) is minimised over a wide log grid,
# then refined. This finds the global optimum (no dependence on starting values) and gives a
# profile curve for theta.

MODELS = {
    #  name      phi(d, theta)                          theta range   offset  n_par  description
    #  (phi = None: log2, lin2 and strexp4 are fitted by their own branch of fit_model)
    'exp3':   (lambda d, t: np.exp(-d / t),             (0.05, 500),  True,   3, 'A exp(-d/lambda) + f0  (manuscript)'),
    'exp2':   (lambda d, t: np.exp(-d / t),             (0.05, 500),  False,  2, 'A exp(-d/lambda)'),
    'pow3':   (lambda d, t: d ** (-t),                  (1e-3, 8),    True,   3, 'A d^-gamma + f0'),
    'pow2':   (lambda d, t: d ** (-t),                  (1e-3, 8),    False,  2, 'A d^-gamma'),
    'gauss3': (lambda d, t: np.exp(-d ** 2 / (2 * t * t)), (0.05, 500), True,  3, 'A exp(-d^2/2s^2) + f0'),
    'log2':   (None,                                    None,         True,   2, 'a + b ln d'),
    'lin2':   (None,                                    None,         True,   2, 'a + b d'),
    'strexp4': (None,                                   None,         True,   4, 'A exp(-(d/lambda)^beta) + f0'),
}


def _lin_solve(phi, c, w, offset):
    """weighted LS of c on [phi, 1]; phi can be (T, N) for a batch of thetas. returns a, b, sse"""
    if w is None:
        w = np.ones_like(c)
    sw = w.sum()
    if offset:
        Sp = phi @ w; Spp = (phi * phi) @ w; Sc = (c * w).sum(); Spc = phi @ (w * c); Scc = (w * c * c).sum()
        det = sw * Spp - Sp * Sp
        det = np.where(np.abs(det) < 1e-300, 1e-300, det)
        a = (sw * Spc - Sp * Sc) / det
        b = (Sc - a * Sp) / sw
        sse = Scc - 2 * a * Spc - 2 * b * Sc + a * a * Spp + 2 * a * b * Sp + b * b * sw
    else:
        Spp = (phi * phi) @ w; Spc = phi @ (w * c); Scc = (w * c * c).sum()
        a = Spc / np.where(Spp == 0, 1e-300, Spp)
        b = np.zeros_like(a)
        sse = Scc - 2 * a * Spc + a * a * Spp
    return a, b, sse


def fit_model(d, c, model='exp3', w=None, ngrid=60):
    """Least-squares fit of one model of MODELS to the pairs (d, c); w = optional weight of each pair.
    exp3, exp2, pow3, pow2, gauss3: theta is profiled on a log grid of `ngrid` values over its range, then refined
    between the two grid points next to the best one. log2, lin2: linear least squares. strexp4: exp3 fits of d**beta
    for 25 values of beta (0.2 to 4) give the start of a bounded least_squares fit of all four parameters.
    Returns a dict:
      model         the model name
      a, b          amplitude and offset (b = 0 for the forms without offset); log2 / lin2: the curve is a*ln(d) + b / a*d + b
      theta         lambda (exp3, exp2, strexp4), gamma (pow3, pow2) or sigma (gauss3); nan for log2 / lin2
      beta          strexp4 only
      sse, n, k     weighted sum of squared residuals, sum of the weights, number of parameters
      at_bound      True if the best theta is the first or last grid value (strexp4: beta or lambda close to a bound)
      profile       (grid of theta, sse at each grid value); profiled models only
      f             the fitted curve as a function of d"""
    if w is None:
        w = np.ones_like(c)
    n_eff = w.sum()
    phi_fn, rng, offset, npar, _ = MODELS[model]
    if model in ('lin2', 'log2'):
        x = d if model == 'lin2' else np.log(d)
        a, b, sse = _lin_solve(x[None, :], c, w, True)
        a, b, sse = a[0], b[0], sse[0]
        f = (lambda dd, a=a, b=b: a * dd + b) if model == 'lin2' else (lambda dd, a=a, b=b: a * np.log(dd) + b)
        return dict(model=model, a=a, b=b, theta=np.nan, sse=sse, n=n_eff, k=2, at_bound=False, f=f)
    if model == 'strexp4':
        best = None
        for beta in np.exp(np.linspace(np.log(0.2), np.log(4), 25)):
            r = fit_model(d ** beta, c, 'exp3', w=w, ngrid=80)          # (d/l)^b = d^b / l^b
            if best is None or r['sse'] < best[1]['sse']:
                best = (beta, r)
        beta0, r0 = best
        lam0 = r0['theta'] ** (1 / beta0)
        lb, ub = np.array([-10, 0.01, -10, 0.05]), np.array([10, 1000, 10, 10])
        x0 = np.clip([r0['a'], lam0, r0['b'], beta0], lb + 1e-6 * (ub - lb), ub - 1e-6 * (ub - lb))   # start inside the bounds
        res = least_squares(lambda p: np.sqrt(w) * (p[0] * np.exp(-(d / p[1]) ** p[3]) + p[2] - c),
                            x0=x0, bounds=(lb, ub))
        A, lam, f0, beta = res.x
        sse = float((w * (A * np.exp(-(d / lam) ** beta) + f0 - c) ** 2).sum())
        return dict(model=model, a=A, b=f0, theta=lam, beta=beta, sse=sse, n=n_eff, k=4,
                    at_bound=bool(beta < 0.06 or beta > 9.9 or lam > 999),
                    f=lambda dd, A=A, lam=lam, f0=f0, beta=beta: A * np.exp(-(dd / lam) ** beta) + f0)
    lo, hi = rng
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), ngrid))
    PHI = np.stack([phi_fn(d, t) for t in grid])
    _, _, sse = _lin_solve(PHI, c, w, offset)
    i = int(np.nanargmin(sse))
    j0, j1 = max(i - 1, 0), min(i + 1, ngrid - 1)

    def obj(lt):
        """SSE at theta = exp(lt), with a and b solved by linear least squares"""
        a, b, s = _lin_solve(phi_fn(d, np.exp(lt))[None, :], c, w, offset)
        return s[0]
    r = minimize_scalar(obj, bounds=(np.log(grid[j0]), np.log(grid[j1])), method='bounded',
                        options=dict(xatol=1e-7))
    t = float(np.exp(r.x))
    a, b, s = _lin_solve(phi_fn(d, t)[None, :], c, w, offset)
    a, b, s = a[0], b[0], s[0]
    return dict(model=model, a=a, b=b, theta=t, sse=s, n=n_eff, k=npar,
                at_bound=bool(i in (0, ngrid - 1)), profile=(grid, sse),
                f=lambda dd, a=a, b=b, t=t: a * phi_fn(dd, t) + b)


def fit_exp3(d, c, w=None):
    """convenience: returns (A, lambda, f0)."""
    r = fit_model(d, c, 'exp3', w=w)
    return r['a'], r['theta'], r['b']


def info_criteria(r):
    """Gaussian log-likelihood, AIC, BIC and RMSE of a fit_model result (residual variance = sse / n).
    n is the sum of the pair weights, so every pair counts as one independent observation."""
    n, k, sse = r['n'], r['k'] + 1, r['sse']          # +1 for the residual variance
    ll = -0.5 * n * (np.log(2 * np.pi * sse / n) + 1)
    return dict(logL=ll, AIC=2 * k - 2 * ll, BIC=k * np.log(n) - 2 * ll, RMSE=np.sqrt(sse / n))


def naive_ci_lambda(d, c):
    """CI of lambda from the scipy curve_fit covariance + t quantile with dof = n_pairs - 3,
    i.e. every pair treated as an independent observation. Returned for comparison only."""
    from scipy.optimize import curve_fit
    from scipy import stats
    A, lam, f0 = fit_exp3(d, c)
    p, cov = curve_fit(lambda x, A, n, f: A * np.exp(-n * x) + f, d, c, p0=[A, 1 / lam, f0])
    se = np.sqrt(np.diag(cov))
    t = stats.t.ppf(0.975, len(d) - 3)
    n_lo, n_hi = p[1] - t * se[1], p[1] + t * se[1]
    return 1 / p[1], 1 / n_hi, 1 / n_lo, se[1] / p[1] ** 2       # lambda, lo, hi, delta-method SE


# --------------------------------------------------------------------------------------------
# 3. dependence-aware uncertainty
# --------------------------------------------------------------------------------------------

def parcel_bootstrap_weights(n_parcels, I, J, rng):
    """Resample parcels with replacement. A pair (i,j) then appears m_i*m_j times
    (pairs between two copies of the same parcel are dropped, there is no distance for them).
    Implemented as weights on the fixed pair list -> exact and fast."""
    m = np.bincount(rng.integers(0, n_parcels, n_parcels), minlength=n_parcels).astype(float)
    return m[I] * m[J]


def block_bootstrap_weights(block_of_parcel, I, J, rng):
    """Spatial block bootstrap: resample whole spatial blocks of parcels."""
    nb = block_of_parcel.max() + 1
    mb = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
    m = mb[block_of_parcel]
    return m[I] * m[J]


def jackknife_parcels(d, c, I, J, n_parcels, stat=lambda r: r['theta']):
    """Leave-one-parcel-out jackknife of the exp3 fit: each parcel in turn is removed with all its pairs and the fit
    is repeated. `stat` takes the value of interest from the fit_model result (default lambda).
    Returns the n_parcels leave-one-out values and their jackknife standard error."""
    vals = []
    for p in range(n_parcels):
        keep = (I != p) & (J != p)
        vals.append(stat(fit_model(d[keep], c[keep], 'exp3')))
    vals = np.asarray(vals)
    se = np.sqrt((n_parcels - 1) / n_parcels * ((vals - vals.mean()) ** 2).sum())
    return vals, se


def binned(d, c, nbins=10, stat='mean'):
    """equal-count (quantile) bins over distance, assigned by bin EDGES; x = mean distance in the bin.
    Returns x, y (mean or median CGE per bin), the number of pairs per bin and the nbins + 1 edges."""
    edges = np.quantile(d, np.linspace(0, 1, nbins + 1))
    idx = np.clip(np.searchsorted(edges, d, side='right') - 1, 0, nbins - 1)
    xs = np.array([d[idx == b].mean() for b in range(nbins)])
    fn = np.mean if stat == 'mean' else np.median
    ys = np.array([fn(c[idx == b]) for b in range(nbins)])
    ns = np.array([(idx == b).sum() for b in range(nbins)])
    return xs, ys, ns, edges



def binned_midpoint(d, c, nbins=20):
    """Binning exactly as DevelopingMouse makeQuantiles.m (Lau et al. 2021):
    nbins equiprobable bins, x = MIDPOINT of the bin edges (not the mean distance in the bin),
    y = mean CGE in [edge_i, edge_i+1). Used only for the Lau-exact comparison."""
    edges = np.quantile(d, np.linspace(0, 1, nbins + 1))
    edges[-1] += 1e-9
    xs = (edges[:-1] + edges[1:]) / 2
    ys = np.array([c[(d >= edges[i]) & (d < edges[i + 1])].mean() for i in range(nbins)])
    return xs, ys

# --------------------------------------------------------------------------------------------
# 4. re-parcellation from voxel data (for parcel-number / seed sensitivity)
# --------------------------------------------------------------------------------------------

def kmeans_parcellate(mask_coords, K, seed=0, n_init=5):
    """Spatial k-means on ALL supplied voxel coordinates (no subsampling).

    The `n_init=5` runs five K-means++ starts and selects the lowest-inertia
    solution. This does NOT enforce connectivity or equal component volumes.
    The caller supplies voxels from ONE anatomical region, so all assigned
    voxels remain inside that region. Use seed=0 for the reference atlas.
    Returns the cluster index (0..K-1) of every row of mask_coords.
    """
    from sklearn.cluster import KMeans
    coords = np.asarray(mask_coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) < K:
        raise ValueError('K-means expects an N x 3 coordinate array with N >= K')
    if K == 1:
        return np.zeros(len(coords), dtype=np.int32)
    km = KMeans(n_clusters=int(K), random_state=int(seed), n_init=int(n_init))
    # fit_predict uses every voxel for both centroid fitting and assignment.
    return km.fit_predict(coords).astype(np.int32)


# --------------------------------------------------------------------------------------------
# 5. anatomy-separated, approximately equal-volume parcellation
# --------------------------------------------------------------------------------------------

def best_n_pieces(x):
    """Number of pieces for a region of x target volumes: the n whose piece size x/n is closest to 1
    (switches from n to n+1 at x = 2n(n+1)/(2n+1): 1.33, 2.40, 3.43, ...). Does not guarantee a strict parcel-volume bound."""
    lo = max(1, int(np.floor(x)))
    return min([lo, lo + 1], key=lambda n: abs(x / n - 1))


def anat_allocation(region_ids, region_vox, N, min_frac=0.75):
    """Pieces per annotated region for a target of N parcels over the whole labelled volume.
    target = total labelled volume / N; regions smaller than min_frac x target are dropped;
    every other region gets best_n_pieces(volume / target). Actual K-means cluster
    volumes can differ: no hard 0.75--4/3 bound is imposed.
    Returns a list of dicts (one per region) and the target volume."""
    region_vox = np.asarray(region_vox, float)
    target = region_vox.sum() / N
    rows = []
    for r, v in zip(region_ids, region_vox):
        x = v / target
        keep = x >= min_frac
        rows.append(dict(region=int(r), voxels=int(v), target_units=float(x), n_parcels=best_n_pieces(x) if keep else 0,
                         dropped=not keep, reason='' if keep else f'smaller than {min_frac:.0%} of one parcel ({v:.0f} < {min_frac * target:.0f} voxels)'))
    return rows, target


def anat_parcellate(seg, N, seed=0, min_frac=0.75):
    """Anatomy-separated parcellation of a label volume `seg` (0 = background): every parcel lies inside one
    annotated region, parcels are approximately equal in volume (allocation above), and each kept region is
    split by k-means on its voxel coordinates. Returns (parcellation with labels 1..K and 0 = background or
    dropped region, allocation rows, target volume, region of each parcel label)."""
    ids, vox = np.unique(seg[seg > 0], return_counts=True)
    rows, target = anat_allocation(ids, vox, N, min_frac)
    out = np.zeros(seg.shape, np.int32)
    parcel_region, nxt = [], 1
    for row in rows:
        if row['dropped']:
            continue
        coords = np.argwhere(seg == row['region'])
        lab = np.zeros(len(coords), int) if row['n_parcels'] == 1 else kmeans_parcellate(coords, row['n_parcels'], seed=seed)
        out[tuple(coords.T)] = lab + nxt
        parcel_region += [row['region']] * row['n_parcels']
        row['first_label'], row['last_label'] = nxt, nxt + row['n_parcels'] - 1
        nxt += row['n_parcels']
    return out, rows, target, np.array(parcel_region)

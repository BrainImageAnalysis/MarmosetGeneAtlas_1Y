"""Shared helpers for the AuA1 analyses (patches 3922 = animal 724, 3851 = animal 725) on the direct Visium -> BMCR
registrations (tobmcr_2026_similarity = main text, tobmcr_2026_affine = supplementary).

Spot positions in BMCR come from 10_tobmcr_quick.py (outputs/bmcr/<patch>/spots_bmcr_<reg>.csv).
This module provides:
  * visium(patch)            in-tissue spots, log-normalised expression and the spot smoother (sigma 100 um)
  * spots_bmcr(patch, reg)   BMCR voxel coordinates of each spot
  * ish_at_spots(patch, reg) every ISH segmentation map (bmcr_map) read at the spots, cached in outputs/aua1/
  * gene_table(...)          Visium gene <-> ISH stack pairs with the 'informative' flags
"""
import os, glob
import numpy as np, pandas as pd, scanpy as sc
from scipy.spatial import cKDTree
from scipy import sparse
from scipy.stats import rankdata
import vq_common as v, vq_bmcr as vb

PATCHES = {'3922_724_AuA1': '724', '3851_725_AuA1': '725'}        # patch -> animal
REGS = ['similarity', 'affine']
OUT_A = f'{v.OUT}/aua1'; os.makedirs(OUT_A, exist_ok=True)
FIG_A = f'{v.FIG}/aua1'; os.makedirs(FIG_A, exist_ok=True)
# Figure 5 marker genes and the ISH stack shown for each (as in the published figure)
FIG_GENES = [('PRKCD', 'PRKCD_1Y_383-7'), ('CPLX3', 'CPLX3_1Y_451-7'), ('ETV1', 'ETV1_1Y_329-11'),
             ('PVALB', 'PVALB_1Y_383-4'), ('PDE10A', 'PDE10A_1Y_329-7'), ('CRYAB', 'CRYAB_1Y_465-5'),
             ('NR4A2', 'NR4A2_1Y_469-4')]
# A gene-ISH pair is 'informative' only if both maps vary across the patch (a rank correlation needs variance):
MIN_DET = 0.05        # Visium: gene detected (>= 1 UMI) in >= 5 % of spots
MIN_ISH_FRAC = 0.05   # ISH: segmentation probability > 0 at >= 5 % of spots ...
MIN_ISH_SD = 0.02     # ... and SD of the probability across spots >= 0.02
SIGMA_UM = 100.0      # Visium smoothing (Gaussian sigma), ~ the 0.1 mm ISH voxel size


def smoother(pxl_row, pxl_col, um_per_px, sigma_um=SIGMA_UM):
    """Row-normalised Gaussian weights between spots (truncated at 3 sigma), from spot centres in physical um."""
    P = np.c_[pxl_row, pxl_col] * um_per_px
    pr = cKDTree(P).query_pairs(3 * sigma_um, output_type='ndarray'); n = len(P)
    ii = np.r_[pr[:, 0], pr[:, 1], np.arange(n)]; jj = np.r_[pr[:, 1], pr[:, 0], np.arange(n)]
    W = sparse.csr_matrix((np.exp(-((P[ii] - P[jj]) ** 2).sum(1) / (2 * sigma_um ** 2)), (ii, jj)), shape=(n, n))
    return sparse.diags(1 / np.asarray(W.sum(1)).ravel()) @ W


def visium(patch):
    """In-tissue spots: AnnData with log(1 + counts scaled to the median total), raw counts in .layers['counts'],
    and the smoother W (multiply W @ x to smooth a per-spot vector)."""
    P = vb.Patch(patch)
    ad = sc.read_10x_h5(P.h5); ad.var_names_make_unique()
    ad.obs = ad.obs.join(P.positions()); ad = ad[ad.obs.in_tissue == 1].copy()
    ad.layers['counts'] = ad.X.copy()
    sc.pp.normalize_total(ad); sc.pp.log1p(ad)
    W = smoother(ad.obs.pxl_row.values, ad.obs.pxl_col.values, P.um_per_fullres())
    return ad, W


def spots_bmcr(patch, reg):
    """BMCR voxel coordinates (bmcr_x, bmcr_y, bmcr_z) of the spots, indexed by barcode (table of 10_tobmcr_quick.py)."""
    return pd.read_csv(f'{v.OUT}/bmcr/{patch}/spots_bmcr_{reg}.csv', index_col=0)


def _cache_file(patch, reg):
    """Path of the cached ISH values at the spots of one patch and registration."""
    return f'{OUT_A}/ish_at_spots_{patch}_{reg}.npz'


def build_ish_cache(force=False):
    """Read every bmcr_map once and sample it at the spots of all patch x registration sets (trilinear; NaN outside
    the volume). Saves one .npz per set: ids (ISH stack names), barcodes, Y (spots x stacks, float32)."""
    sets = [(p, r) for p in PATCHES for r in REGS]
    spot_file = lambda p, r: f'{v.OUT}/bmcr/{p}/spots_bmcr_{r}.csv'
    fresh = all(os.path.exists(_cache_file(p, r)) and
                os.path.getmtime(_cache_file(p, r)) >= os.path.getmtime(spot_file(p, r)) for p, r in sets)
    if not force and fresh:            # cache exists and is newer than every spot-position file
        return
    print('building ISH cache (spot positions changed or no cache yet) ...', flush=True)
    pos = {s: spots_bmcr(*s) for s in sets}
    dirs = vb.bmcr_gene_dirs(); ids = [os.path.basename(d) for d in dirs]
    Y = {s: np.full((len(pos[s]), len(dirs)), np.nan, np.float32) for s in sets}
    for j, d in enumerate(dirs):
        vol = vb.load_bmcr_map(d)
        for s in sets:
            Y[s][:, j] = vb.sample_trilinear(vol, pos[s][['bmcr_x', 'bmcr_y', 'bmcr_z']].to_numpy())
        if j % 50 == 0:
            print(f'  ISH maps sampled: {j}/{len(dirs)}', flush=True)
    for s in sets:
        np.savez_compressed(_cache_file(*s), ids=np.array(ids), barcodes=pos[s].index.to_numpy(), Y=Y[s])


def ish_at_spots(patch, reg, barcodes):
    """DataFrame spots x ISH stacks (segmentation probability at each spot), rows ordered as `barcodes`."""
    z = np.load(_cache_file(patch, reg), allow_pickle=True)
    return pd.DataFrame(z['Y'], index=z['barcodes'], columns=z['ids']).loc[barcodes]


def ish_informative(y):
    """True if the ISH values y at the spots are > 0 at >= MIN_ISH_FRAC of the spots and have SD >= MIN_ISH_SD
    (spots outside the volume, NaN, are left out)."""
    y = y[np.isfinite(y)]
    return len(y) > 0 and (y > 0).mean() >= MIN_ISH_FRAC and y.std() >= MIN_ISH_SD


def gene_table(ad, Y):
    """One row per ISH stack whose gene is measured by Visium: detection fraction, ISH coverage and 'informative'."""
    vis = {g.upper(): g for g in ad.var_names}
    counts = ad.layers['counts'].tocsc()
    rows = []
    for sid in Y.columns:
        sym = sid.split('_1Y_')[0].upper()
        if sym not in vis:
            continue
        k = ad.var_names.get_loc(vis[sym])
        det = float((counts[:, k].toarray().ravel() > 0).mean())
        y = Y[sid].to_numpy()
        rows.append(dict(ish_id=sid, gene=sym, visium_gene=vis[sym], visium_detect_frac=det,
                         ish_nonzero_frac=float(np.nanmean(y > 0)), ish_sd=float(np.nanstd(y)),
                         informative=bool(det >= MIN_DET and ish_informative(y))))
    return pd.DataFrame(rows)


def rank_matrix(M):
    """Column-wise ranks, centred and scaled, so that (R1.T @ R2) / n gives Spearman rho between columns.
    Rows with any NaN must be removed beforehand."""
    R = np.apply_along_axis(rankdata, 0, M)
    R = R - R.mean(0); sd = R.std(0); sd[sd == 0] = np.nan
    return R / sd


# ---------------------------------------------------------------- display colours / background
HE_FADE = 0.10        # H&E blended 10 % towards white (90 % of the original contrast kept); 0 = original, 1 = white


def vivid(c, sat=0.92, lmin=0.42, lmax=0.52):
    """A more saturated version of an RGB colour with the same hue (HLS saturation raised, lightness clamped), so
    cluster colours keep the identity of the published (matplotlib tab10) colours but read more strongly."""
    import colorsys
    h, l, s = colorsys.rgb_to_hls(*c[:3])
    return colorsys.hls_to_rgb(h, min(max(l, lmin), lmax), sat)


def cluster_colour(number, published=True):
    """Colour of a cluster: tab10 by (published) cluster number, made vivid. For patches other than 3922
    (published=False) gray (tab10 index 7) is skipped so that no cluster is gray on the H&E."""
    import matplotlib.pyplot as plt
    tab = plt.get_cmap('tab10').colors
    base = tab[number % 10] if published else [c for i, c in enumerate(tab) if i != 7][number % 9]
    return vivid(base)

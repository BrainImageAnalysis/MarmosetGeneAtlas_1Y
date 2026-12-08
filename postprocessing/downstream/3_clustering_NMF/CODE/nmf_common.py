"""Shared helpers for the NMF analysis (Fig. 2, clusters).

NMF input on all voxels of the left-hemisphere volume (build_X), used for the
reference k = 8 model of step1_verify_and_full_sweep.py:

  raw   : 237 BMCR-aligned gene expression volumes (left hemisphere,
          128 x 225 x 230 voxels at 0.1 mm, values 0-2), from
          1_CGE/OUTPUTS/FOR_REVISIONS/rosa_revision_20250408/WHOLEBRAIN/
          0stpt_w_added_kmeans_regionbyregion_1_WHOLEBRAIN.npy
  step 1: each gene z-scored across all voxels (population SD, torch float32)
  step 2: the whole gene x voxel matrix min-max scaled to [0, 1] with ONE
          global min and max (needed because NMF requires X >= 0)
  NMF   : sklearn.decomposition.NMF(n_components=8), all other arguments at
          their defaults (init='nndsvda', solver='cd', beta_loss='frobenius',
          tol=1e-4, max_iter=200, no regularisation)

The brain-masked versions (build_X_masked, downsample2_masked) use brain voxels
only; they are the input of cluster_genes_nmf_brainmask_select_k.ipynb.

The module is imported, not run:
  step1_verify_and_full_sweep.py              imports build_X, corr_rows, match, SAVED_X, OUT
  cluster_genes_nmf_brainmask_select_k.ipynb  imports load_brain_mask, build_X_masked, downsample2_masked,
                                              corr_rows, match, amari_instability, cophenetic,
                                              ATLAS, ATLAS_LUT, VOL_SHAPE, MASK_FILE, OUT
It writes nothing, except the .npy cache of build_X and build_X_masked when a cache path is given.
"""
import os
import numpy as np

# Paths, and the grid of the gene volumes
#   RAW        the gene expression volumes, one array [237, 1, 128, 225, 230]
#   SAVED_X    stored all-voxel NMF input; step1_verify_and_full_sweep.py compares the output of build_X with it
#   ATLAS      atlas segmentation of the BMCR template; ATLAS_LUT: its label table
#   OUT        output folder of the rank selection
#   VOL_SHAPE  grid of the gene volumes: left hemisphere, 0.1 mm voxels
DOWNSTREAM = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))   # postprocessing/downstream of this repository
RAW = DOWNSTREAM + '/1_CGE/OUTPUTS/FOR_REVISIONS/rosa_revision_20250408/WHOLEBRAIN/0stpt_w_added_kmeans_regionbyregion_1_WHOLEBRAIN.npy'
SAVED_X = DOWNSTREAM + '/3_clustering_NMF/OUTPUTS/cluster_MIPs/OUT_4_koike/all_genes_norm_4nmf2.pt'
ATLAS = DOWNSTREAM + '/DATA/resliced_2024/STPT_population_average-atlas_segmentation_resliced2024.nii.gz'
ATLAS_LUT = DOWNSTREAM + '/DATA/STPT_population_average-atlas_segmentation.txt'
OUT = DOWNSTREAM + '/3_clustering_NMF/OUTPUTS/rank_selection'
VOL_SHAPE = (128, 225, 230)


# ---- all-voxel versions (step1_verify_and_full_sweep.py) ------------------------------------------------
def build_X(cache=None):
    """Return the 237 x 6,624,000 float32 NMF input (all voxels of the left-hemisphere volume).
    cache: path of a .npy file. If it exists it is loaded; otherwise the matrix is built and saved there."""
    if cache and os.path.exists(cache):
        return np.load(cache)
    import torch
    raw = torch.from_numpy(np.squeeze(np.load(RAW)))          # [237,128,225,230]
    A = raw.view(raw.shape[0], -1)
    means = A.mean(dim=1, keepdim=True)
    stds = A.std(dim=1, keepdim=True, unbiased=False)
    Z = (A - means) / (stds + 1e-32)
    del A, raw
    X = (Z - Z.min()) / (Z.max() - Z.min())
    X = X.numpy()
    if cache:
        np.save(cache, X)
    return X


def downsample2(X):
    """2x2x2 block mean of every gene volume (last odd slice along AP dropped).
    X: [rows, 128*225*230]. Returns [rows, 64*112*115]."""
    V = X.reshape(X.shape[0], *VOL_SHAPE)[:, :, :224, :]
    g, a, b, c = V.shape
    return V.reshape(g, a // 2, 2, b // 2, 2, c // 2, 2).mean(axis=(2, 4, 6)).reshape(g, -1)


# ---- brain-masked versions (cluster_genes_nmf_brainmask_select_k.ipynb) ---------------------------------
# brain mask on the BMCR grid, in the root folder of the repository
MASK_FILE = os.path.normpath(os.path.join(DOWNSTREAM, '..', '..', 'gene_avg_sym_2024_resliced_mask2.nii.gz'))


def load_brain_mask():
    """Brain mask on the NMF grid: left hemisphere, AP slices 93-317 (same crop as the gene volumes).
    Returns a boolean array of shape VOL_SHAPE."""
    import nibabel as nib
    m = np.asarray(nib.load(MASK_FILE).dataobj)[:, 93:318, :]
    m = m[:m.shape[0] // 2] > 0
    assert m.shape == VOL_SHAPE
    return m


def build_X_masked(mask, cache=None):
    """NMF input restricted to brain voxels: 237 x n_brain float32.
    Same steps as build_X, but every statistic uses brain voxels only:
      each gene z-scored over the brain voxels (population SD), then the matrix min-max scaled to [0, 1].
    mask: boolean array of shape VOL_SHAPE (load_brain_mask) or its flattened version.
    cache: path of a .npy file. If it exists it is loaded; otherwise the matrix is built and saved there."""
    if cache and os.path.exists(cache):
        return np.load(cache)
    raw = np.load(RAW, mmap_mode='r')                             # [237, 1, 128, 225, 230]
    flat = mask.ravel()
    X = np.empty((raw.shape[0], int(flat.sum())), np.float32)
    for g in range(raw.shape[0]):
        x = np.asarray(raw[g, 0], np.float64).ravel()[flat]
        X[g] = (x - x.mean()) / (x.std() + 1e-32)
    X -= X.min(); X /= X.max()
    if cache:
        np.save(cache, X)
    return X


def downsample2_masked(Xm, mask, min_frac=0.5):
    """2x2x2 block mean over BRAIN voxels only (last odd AP slice dropped).
    Xm: [rows, n_brain] in mask order. Blocks with fewer than min_frac*8 brain voxels are dropped.
    Returns (Xd [rows, n_blocks_kept], keep [bool over the 64*112*115 block grid])."""
    rows = Xm.shape[0]
    m = mask[:, :224, :]
    cnt = m.reshape(64, 2, 112, 2, 115, 2).sum(axis=(1, 3, 5)).ravel()
    keep = cnt >= min_frac * 8
    out = np.empty((rows, int(keep.sum())), np.float32)
    flat = mask.ravel()
    for r in range(rows):
        v = np.zeros(flat.size, np.float32); v[flat] = Xm[r]
        v = v.reshape(VOL_SHAPE)[:, :224, :]
        s = v.reshape(64, 2, 112, 2, 115, 2).sum(axis=(1, 3, 5)).ravel()
        out[r] = s[keep] / cnt[keep]
    return out, keep


# ---- comparison of NMF solutions -------------------------------------------------------------------------
def corr_rows(A, B):
    """Pearson correlation between every row of A and every row of B. Returns [rows of A, rows of B]."""
    A = np.asarray(A, np.float64); B = np.asarray(B, np.float64)   # float32 sums over ~1e6 voxels are inaccurate
    A = A - A.mean(1, keepdims=True); B = B - B.mean(1, keepdims=True)
    A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-30
    B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-30
    return A @ B.T


def match(C):
    """Hungarian matching on a correlation matrix (one-to-one pairs of rows and columns with the largest summed
    correlation). Returns (correlations of the matched pairs, their column indices)."""
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-C)
    return C[r, c], c


def amari_instability(C):
    """Amari-type dissimilarity of Wu et al. 2016 (PNAS 113:4290), 0 = identical."""
    k = C.shape[0]
    return (2 * k - C.max(0).sum() - C.max(1).sum()) / (2 * k)


def cophenetic(consensus):
    """Brunet et al. 2004 cophenetic correlation of a consensus matrix."""
    from scipy.cluster.hierarchy import linkage, cophenet
    from scipy.spatial.distance import squareform
    D = 1 - consensus
    np.fill_diagonal(D, 0)
    d = squareform(D, checks=False)
    return cophenet(linkage(d, 'average'), d)[0]

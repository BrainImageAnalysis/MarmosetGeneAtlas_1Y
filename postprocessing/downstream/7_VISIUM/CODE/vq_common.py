# Paths, constants and helpers shared by all scripts.
"""Shared paths, loaders and coordinate mapping for the Visium <-> ISH quantitative analysis.

Coordinate chain (sample 3922_724_AuA1, the patch in the paper's Visium figure):

  Visium spot (pxl_row_in_fullres, pxl_col_in_fullres)
    -> lowres image pixel (row, col)          x tissue_lowres_scalef
    -> Slicer 'move_1' physical (LPS) coords  x 0.25 (spacing written by save_visium_spatial_as_nii.ipynb;
                                                 PIL array row -> NIfTI i, col -> j)
    -> Slicer 'fixed_1' physical coords       inverse of tobmcr/Transform.txt (ITK maps fixed -> moving)
    -> fixed pixel (i, j)                      fixed spacing 1, direction diag(-1,-1,1) RAS == +i,+j LPS
    -> R08_0466 subject stack voxel            stack[x=j, section=49, z=i]   (imgRGB_10592 is index 49)

Verified: move.nii.gz == tissue_lowres_image.png (r=1.0); fixed.nii.gz == subject_img[:,49,:].T (r=0.94, best of 90);
the least-squares rigid fit of the 7 landmark pairs reproduces Transform.txt (angle 11.34 deg, scale 1).
Subject-space in-plane pixel = 44.64 um (gene_org voxel size of the ISH pipeline).

Imported (as v) by the scripts 01, 10, 11, 16 and 17, by vq_bmcr.py and vq_aua1.py, and by visium_aua1_pipeline.ipynb.
Importing it creates the folders outputs/ and figures/ next to the code folder (OUT, FIG). PROJ and PROCESSED are the
data folders. PROJ (environment variable VISIUM_PROJ) holds the Visium data, placed as listed in visium/0README.md of
the data release; PROCESSED (environment variable ATLAS_DATA) is the folder of the data release with the ISH stacks.
"""
import os, json, glob
import numpy as np
import pandas as pd
import nibabel as nib

PROJ = os.environ.get('VISIUM_PROJ', '/path/to/visium_project')
VQ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder = parent of the code folder
OUT = f'{VQ}/outputs'
FIG = f'{VQ}/figures'
VIS = f'{PROJ}/onishi_visium_mmtd01/MMTD-01/visium_from_onishi/3922-724-1-year-female-marmoset-AuA1_outs/'
REG = f'{PROJ}/onishi_visium_mmtd01/MMTD-01/spatial_only/3922_724_AuA1/tobmcr/'
PROCESSED = os.environ.get('ATLAS_DATA', '/path/to/MarmosetGeneAtlas_1Y')
GENE_ROOT = f'{PROCESSED}/by_gene_all'
FIXED_MID, FIXED_SECTION_IDX = 'R08_0466', 49          # CAMK2A_1Y_466-5, imgRGB_10592

ISH_UM = 44.64            # subject-space in-plane pixel (um)
MOVE_SPACING = 0.25       # Slicer spacing of move.nii.gz (lowres pixels)
SPOT_DIAM_UM = 55.0       # Visium spot diameter (the capture area itself)
# Space Ranger's spot_diameter_fullres is not 55 um; it is ~65 um (spot plus margin).
# The physical scale comes from the spot pitch (centre-to-centre 100 um): use um_per_fullres_px().
SPOT_PITCH_UM = 100.0     # Visium centre-to-centre spacing

# Figure pairs: Visium cluster -> marker gene shown against ISH (Fig. visium)
FIG_PAIRS = [(0, 'PRKCD'), (1, 'CPLX3'), (2, 'ETV1'), (3, 'PVALB'), (4, 'PDE10A'), (6, 'CRYAB'), (9, 'NR4A2')]

for d in (OUT, FIG):
    os.makedirs(d, exist_ok=True)


# ---------------------------------------------------------------- landmarks / transform
def read_landmarks(path):
    """Read a 3D Slicer markups file: {label: (x, y) position}; the third coordinate is dropped."""
    pts = json.load(open(path))['markups'][0]['controlPoints']
    return {p['label']: np.array(p['position'][:2], float) for p in pts}


def landmark_pairs():
    """Landmarks of REG that have the same label in both files: (labels, move positions (N,2), fixed positions (N,2))."""
    F = read_landmarks(REG + 'fixed-landmarks.mrk.json')
    M = read_landmarks(REG + 'move_1-landmarks.mrk.json')
    keys = sorted(set(F) & set(M))
    return keys, np.array([M[k] for k in keys]), np.array([F[k] for k in keys])   # move, fixed (Slicer mm-units)


def read_itk_affine2d(path=REG + 'Transform.txt'):
    """ITK AffineTransform_double_3_3 -> (A 2x2, centre c, translation t); maps FIXED -> MOVING."""
    lines = open(path).read().splitlines()
    par = np.array([float(v) for v in [l for l in lines if l.startswith('Parameters')][0].split()[1:]])
    fix = np.array([float(v) for v in [l for l in lines if l.startswith('FixedParameters')][0].split()[1:]])
    A3 = par[:9].reshape(3, 3); t3 = par[9:]
    return A3[:2, :2], fix[:2], t3[:2]


def move_to_fixed(P, A=None, c=None, t=None):
    """Slicer move_1 physical coords (N,2) -> fixed physical coords (inverse ITK transform)."""
    if A is None:
        A, c, t = read_itk_affine2d()
    return np.linalg.solve(A, (P - c - t).T).T + c


def fixed_to_move(P, A=None, c=None, t=None):
    """Fixed physical coords (N,2) -> Slicer move_1 physical coords (the ITK transform as saved)."""
    if A is None:
        A, c, t = read_itk_affine2d()
    return (P - c) @ A.T + c + t


def fit_transform(X, Y, mode='rigid'):
    """Least-squares X->Y. mode: rigid | similarity | affine. Returns (f, linear part)."""
    if mode == 'affine':
        R = np.linalg.lstsq(np.c_[X, np.ones(len(X))], Y, rcond=None)[0]
        return (lambda P: np.c_[P, np.ones(len(P))] @ R), R[:2].T
    mx, my = X.mean(0), Y.mean(0); A0, B0 = X - mx, Y - my
    U, S, Vt = np.linalg.svd(B0.T @ A0)
    D = np.diag([1, np.sign(np.linalg.det(U @ Vt))]); Rm = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (A0 ** 2).sum() if mode == 'similarity' else 1.0
    return (lambda P: s * (P - mx) @ Rm.T + my), s * Rm


# ---------------------------------------------------------------- Visium
def load_visium(raw=False):
    """AnnData of sample 3922 (filtered count matrix of VIS) with the spot table joined to .obs: in_tissue, array_row,
    array_col, pxl_row, pxl_col (full-resolution pixels); .obsm['spatial'] = (pxl_col, pxl_row). `raw` is not used."""
    import scanpy as sc
    ad = sc.read_10x_h5(VIS + 'filtered_feature_bc_matrix.h5')
    ad.var_names_make_unique()
    pos = pd.read_csv(VIS + 'spatial/tissue_positions_list.csv', header=None,
                      names=['barcode', 'in_tissue', 'array_row', 'array_col', 'pxl_row', 'pxl_col']).set_index('barcode')
    ad.obs = ad.obs.join(pos)
    ad.obsm['spatial'] = ad.obs[['pxl_col', 'pxl_row']].to_numpy(float)
    return ad


def scalefactors():
    """Space Ranger scale factors of sample 3922 (spatial/scalefactors_json.json)."""
    return json.load(open(VIS + 'spatial/scalefactors_json.json'))


def spots_to_fixed(pxl_row, pxl_col, transform=None):
    """Visium full-res pixel coords -> fixed (subject slice) pixel coords (i=row, j=col of fixed array).
    transform: optional callable move->fixed (default: saved Slicer transform)."""
    s = scalefactors()['tissue_lowres_scalef']
    P = np.c_[pxl_row * s, pxl_col * s] * MOVE_SPACING
    return (transform or move_to_fixed)(P)


def um_per_fullres_px(pxl_row, pxl_col):
    """Micrometres per full-resolution pixel, from the Visium spot pitch (nearest-neighbour centre distance = 100 um)."""
    from scipy.spatial import cKDTree
    xy = np.c_[pxl_row, pxl_col].astype(float)
    d, _ = cKDTree(xy).query(xy, k=2)
    return SPOT_PITCH_UM / np.median(d[:, 1])


def visium_lowres_um():
    """Micrometres per pixel of the Visium lowres image of sample 3922."""
    sf = scalefactors()
    pos = load_visium().obs
    return um_per_fullres_px(pos.pxl_row, pos.pxl_col) / sf['tissue_lowres_scalef']


# ---------------------------------------------------------------- ISH
def gene_dirs():
    """Folders of the 1-year-old ISH stacks in GENE_ROOT (<GENE>_1Y_<tag>, e.g. CAMK2A_1Y_466-5), sorted."""
    return sorted(glob.glob(f'{GENE_ROOT}/*_1Y_*'))


def gene_symbol(d):
    """Gene symbol of an ISH stack folder: the part of its name before '_1Y_'."""
    return os.path.basename(d.rstrip('/')).split('_1Y_')[0]


def mid_of(d):
    """Marmoset id of an ISH stack folder: '<GENE>_1Y_466-5' -> 'R08_0466'. A tag whose first part does not have three
    characters is returned as it is."""
    tag = os.path.basename(d.rstrip('/')).split('_1Y_')[1]        # e.g. 466-5
    return 'R08_0' + tag.split('-')[0] if len(tag.split('-')[0]) == 3 else tag


def load_subject_slice(gene_dir, kind='map', idx=FIXED_SECTION_IDX):
    """Return the subject-space section as a 2D array in FIXED orientation (i=row, j=col)."""
    v = nib.load(f'{gene_dir}/subject_{kind}.nii.gz').dataobj
    a = np.asarray(v[:, idx, :])
    if a.dtype.names:   # RGB structured
        a = np.stack([a[n] for n in a.dtype.names], -1).astype(np.float32)
    return np.swapaxes(a, 0, 1).astype(np.float32)


def sample_bilinear(img, ij):
    """Bilinear values of the 2D array img at the points ij (N,2) = (row, column); NaN outside the image."""
    from scipy.ndimage import map_coordinates
    return map_coordinates(img, [ij[:, 0], ij[:, 1]], order=1, mode='constant', cval=np.nan)


def disk_mean(img, ij, radius_px):
    """Mean of img over a disk (radius in pixels) around each point, bilinear on a sub-pixel grid."""
    r = np.linspace(-radius_px, radius_px, 5)
    off = np.array([(a, b) for a in r for b in r if a * a + b * b <= radius_px ** 2 + 1e-9])
    vals = np.stack([sample_bilinear(img, ij + o) for o in off], 1)
    return np.nanmean(vals, 1)


def ish_brain_mask():
    """Whole-brain mask of the fixed section (grey + white matter). Otsu would keep grey matter only, because
    pale white matter (~0.82) is close to the slide background (~0.895); threshold just below background."""
    from scipy import ndimage as ndi
    fs = ndi.gaussian_filter(nib.load(REG + 'fixed.nii.gz').get_fdata()[:, :, 0], 1.5)
    bg = np.median(np.r_[fs[:20].ravel(), fs[-20:].ravel(), fs[:, :20].ravel(), fs[:, -20:].ravel()])
    m = ndi.binary_fill_holes(ndi.binary_opening(fs < bg - 0.04, iterations=2))
    lab, _ = ndi.label(m)
    return lab == (np.bincount(lab.ravel())[1:].argmax() + 1)


def spot_smoother(pxl_row, pxl_col, sigma_um=SPOT_PITCH_UM):
    """Row-normalised Gaussian weight matrix over spots (sigma in um), for spatial smoothing of Visium values."""
    from scipy.spatial import cKDTree
    from scipy import sparse
    um_per_fullres = um_per_fullres_px(pxl_row, pxl_col)
    P = np.c_[pxl_row, pxl_col] * um_per_fullres
    tr = cKDTree(P); pairs = tr.query_pairs(3 * sigma_um, output_type='ndarray')
    n = len(P); i = np.r_[pairs[:, 0], pairs[:, 1], np.arange(n)]; j = np.r_[pairs[:, 1], pairs[:, 0], np.arange(n)]
    w = np.exp(-((P[i] - P[j]) ** 2).sum(1) / (2 * sigma_um ** 2))
    W = sparse.csr_matrix((w, (i, j)), shape=(n, n))
    return sparse.diags(1 / np.asarray(W.sum(1)).ravel()) @ W


def rigid_about(P, centre, theta_deg, shift):
    """Rotate the points P (N,2) by theta_deg about `centre`, then add `shift`."""
    th = np.radians(theta_deg); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return (P - centre) @ R.T + centre + shift

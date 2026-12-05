"""Visium patch -> BMCR mapping using the user's Slicer registrations (registration/ folders, 2023) and the
pipeline subject->BMCR warp. No registration is redone.

Chain for one patch:
  spot fullres px -> lowres px (x tissue_lowres_scalef) -> Slicer move coords (x move.nii.gz spacing, row->i, col->j)
  -> Slicer fixed coords (inverse of registration/Transform; ITK maps fixed->moving)
  -> fixed pixel (i, j) on the R08_0478 Nissl section (spacing 1, LPS == +i,+j)
  -> R08_0478 subject stack voxel (a0 = j, a1 = section index, a2 = i)
  -> BMCR voxel via the inverse of PROCESSED/by_mid/R08_0478/warp_g.tar.gz

warp_g.tar.gz is a torch.save zip (despite the name) holding one float32 tensor (1, 256, 225, 230, 3): a grid_sample
grid over BMCR voxels x 0..255, y 93..317, z 0..229, giving for each BMCR voxel the normalised sampling position in the
subject stack. Verified convention (align_corners=True): subject axis a0 <- -g[...,2], a1 <- -g[...,1], a2 <- -g[...,0];
resampling subject_map through it reproduces bmcr_map (r = 0.95/0.94 for two R08_0466 genes, 0.88/0.87 for two
R08_0478 genes).
Nissl section index: Nissl/backlit sections are numbered 10000 + 12 k -> k (img_10588 -> 49; verified for 3922:
fixed.nii.gz matches R08_0478 backlit stack section 49, Dice 0.971, neighbours 0.81-0.83).
"""
import os, re, glob, zipfile
import numpy as np, pandas as pd, nibabel as nib
from scipy.spatial import cKDTree
import vq_common as v

SPATIAL = f'{v.PROJ}/onishi_visium_mmtd01/MMTD-01/spatial_only'
VISROOT = f'{v.PROJ}/onishi_visium_mmtd01/MMTD-01/visium_from_onishi'
BMCR_Y0 = 93                       # first BMCR y slice covered by the warp grid
SUBJ_SHAPE = (797, 90, 722)
BMCR_SHAPE = (256, 356, 230)


# ---------------------------------------------------------------- warp
def load_warp(mid):
    p = f'{v.PROCESSED}/by_mid/{mid}/warp_g.tar.gz'
    z = zipfile.ZipFile(p)
    name = [n for n in z.namelist() if n.endswith('/data/0')][0]
    return np.frombuffer(z.read(name), '<f4').reshape(256, 225, 230, 3)


def grid_to_subject(G):
    """BMCR-voxel grid -> subject voxel indices (a0, a1, a2), align_corners=True."""
    return np.stack([(-G[..., c] + 1) / 2 * (n - 1) for c, n in zip((2, 1, 0), SUBJ_SHAPE)], -1)


class WarpInverter:
    """Subject voxel -> BMCR voxel, by local affine fits to the forward (BMCR -> subject) lookup near a section."""

    def __init__(self, mid, section_idx, half_width=3.0, a1_scale=6.0, k=40):
        S = grid_to_subject(load_warp(mid))
        sel = np.abs(S[..., 1] - section_idx) <= half_width
        self.bmcr = np.argwhere(sel).astype(float); self.bmcr[:, 1] += BMCR_Y0
        self.subj = S[sel].astype(float)
        self.scale = np.array([1.0, a1_scale, 1.0])         # section axis is ~6x coarser than in-plane
        self.tree = cKDTree(self.subj * self.scale); self.k = k
        self.S_full = S

    def __call__(self, P):
        """P: (N,3) subject voxel coords -> (N,3) BMCR voxel coords (x, y, z) in the full 256x356x230 grid."""
        d, idx = self.tree.query(P * self.scale, k=self.k)
        X = self.subj[idx] - P[:, None, :]                      # (N,k,3) neighbours relative to P
        A = np.concatenate([X, np.ones(X.shape[:2] + (1,))], 2)  # (N,k,4)
        Y = self.bmcr[idx]                                      # (N,k,3)
        AtA = A.transpose(0, 2, 1) @ A + 1e-9 * np.eye(4)
        coef = np.linalg.solve(AtA, A.transpose(0, 2, 1) @ Y)   # (N,4,3)
        self.last_nn_dist = d[:, 0]
        return coef[:, 3, :]                                    # local affine evaluated at P (intercept)

    def mapped(self, P, max_nn=6.0):
        """True where a warp grid point lies within max_nn (scaled subject units: in-plane px, sections x6) of P,
        i.e. the position is interpolated, not extrapolated beyond the warp's coverage. Typical NN distance ~1-2."""
        d, _ = self.tree.query(P * self.scale, k=1)
        return d <= max_nn

    def forward(self, B):
        """BMCR voxel coords -> subject coords by trilinear interpolation of the grid (for round-trip checks)."""
        from scipy.ndimage import map_coordinates
        Bc = B.copy(); Bc[:, 1] -= BMCR_Y0
        return np.stack([map_coordinates(self.S_full[..., c], Bc.T, order=1, mode='nearest') for c in range(3)], 1)


# ---------------------------------------------------------------- patches
PFC_DIR = f'{SPATIAL}/0mappfcnissl_to_0478marm-aligned_space'
ALL_PATCHES = sorted(d for d in os.listdir(SPATIAL) if d[:1] in '34' and os.path.isdir(f'{SPATIAL}/{d}'))


class Patch:
    """One registered Visium patch.

    PFC patches (42xx): fixed.nii.gz is Onishi's PFC Nissl after the user's Slicer registration to R08_0478
    img_10000 (0mappfcnissl_to_0478marm-aligned_space/moved.nii.gz; same physical frame as img_10000: origin 0,
    spacing 1, verified by overlay). So their fixed coordinates are R08_0478 section 0 coordinates. The symlinks
    point at an unmounted server path; the mounted copy is used. 4265's 0readme also lists img_11068, but its
    fixed.nii.gz is the PFC image, so section 0 is used (confirmed by the user).
    3847: the fixed image is fixed_subject.nii.gz. 3849: only Transform_1.mat (ITK MATLAB v4); Transform_1.mat matches
    the landmarks (fixed->moving), 'Transform_1 (-).mat'/.h5 is its inverse.
    """

    def __init__(self, name):
        self.name = name
        self.dir = f'{SPATIAL}/{name}'
        self.reg = f'{self.dir}/registration'
        sid = name.split('_')[0]
        self.visium = [d for d in sorted(glob.glob(f'{VISROOT}/{sid}*')) if os.path.isdir(d)][0] + '/'
        h5 = sorted(glob.glob(self.visium + '*filtered_feature_bc_matrix.h5'))
        self.h5 = h5[0]
        readme = open(f'{self.dir}/0readme.txt').read()
        fx = f'{self.dir}/fixed.nii.gz'
        self.pfc = os.path.islink(fx) and '0mappfcnissl' in os.readlink(fx)
        if self.pfc:
            self.section_number = 10000
        else:
            sec = re.search(r'img_(\d{5})', readme)
            self.section_number = int(sec.group(1))
        self.section_idx = (self.section_number - 10000) // 12
        self.mid = 'R08_0478'
        mv = nib.load(f'{self.dir}/move.nii.gz')
        self.move_spacing = float(abs(mv.affine[0, 0]))
        assert np.isclose(abs(mv.affine[0, 0]), abs(mv.affine[1, 1]))
        if self.pfc:
            self.fixed_path = f'{PFC_DIR}/moved.nii.gz'          # registration target (PFC Nissl in img_10000 frame)
            self.section_path = f'{PFC_DIR}/fixed.nii.gz'        # the R08_0478 img_10000 section itself
        else:
            fp = [f'{self.dir}/{f}' for f in ('fixed.nii.gz', 'fixed_subject.nii.gz') if os.path.exists(f'{self.dir}/{f}')][0]
            self.fixed_path = self.section_path = fp

    def transform(self):
        txt = glob.glob(f'{self.reg}/Transform.txt')
        if txt:
            return v.read_itk_affine2d(txt[0])
        mats = [m for m in glob.glob(f'{self.reg}/Transform*.mat') if '(-)' not in m]
        import scipy.io as sio
        a = sio.loadmat(mats[0]); k = [x for x in a if x.startswith('AffineTransform')][0]
        par = a[k].ravel(); fix = a['fixed'].ravel()
        return par[:9].reshape(3, 3)[:2, :2], fix[:2], par[9:11]

    def scalefactors(self):
        import json
        return json.load(open(self.visium + 'spatial/scalefactors_json.json'))

    def um_per_fullres(self):
        """um per full-resolution px from the spot pitch (100 um), not from spot_diameter_fullres (~65 um incl. margin)."""
        pos = self.positions()
        return v.um_per_fullres_px(pos.pxl_row.values, pos.pxl_col.values)

    def positions(self):
        return pd.read_csv(self.visium + 'spatial/tissue_positions_list.csv', header=None,
                           names=['barcode', 'in_tissue', 'array_row', 'array_col', 'pxl_row', 'pxl_col']).set_index('barcode')

    def spots_to_fixed(self, pxl_row, pxl_col):
        s = self.scalefactors()['tissue_lowres_scalef']
        A, c, t = self.transform()
        return v.move_to_fixed(np.c_[pxl_row * s, pxl_col * s] * self.move_spacing, A, c, t)

    # The R08_0478 warp grid (BMCR y 93..317) reaches subject sections 3..93; every ISH bmcr_map ends at y = 317 too.
    # Sections 0-2 (frontal pole: the PFC patches, registered to img_10000 = section 0) lie anterior to the atlas.
    # Those patches are mapped with the nearest covered section (3); ap_gap_sections records the shortfall.
    MIN_COVERED_SECTION = 3

    @property
    def mapped_section(self):
        return max(self.section_idx, self.MIN_COVERED_SECTION)

    @property
    def ap_gap_sections(self):
        return self.mapped_section - self.section_idx

    def fixed_to_subject(self, ij):
        return np.c_[ij[:, 1], np.full(len(ij), float(self.mapped_section)), ij[:, 0]]


# ---------------------------------------------------------------- ISH sampling in BMCR
def bmcr_gene_dirs():
    return [d for d in v.gene_dirs() if os.path.exists(f'{d}/bmcr_map.nii.gz')]


def load_bmcr_map(d):
    a = np.asarray(nib.load(f'{d}/bmcr_map.nii.gz').dataobj).astype(np.float32)
    return a / 255.0 if a.max() > 1.5 else a


def sample_trilinear(vol, B):
    from scipy.ndimage import map_coordinates
    return map_coordinates(vol, B.T, order=1, mode='constant', cval=np.nan)


def section_brain_mask(fx, delta=0.035):
    """Brain mask of an R08_0478 Nissl section. Tissue differs from the local background ('paper', the most common
    grey level of the non-white area); holes (white matter, ventricles) are filled; largest components kept
    (both hemispheres if separate)."""
    from scipy import ndimage as ndi
    fx = fx / max(fx.max(), 1e-9)
    fs = ndi.gaussian_filter(fx, 1.5)
    vals = fs[(fs > 0.05) & (fs < 0.98)]
    h, e = np.histogram(vals, bins=200)
    paper = 0.5 * (e[h.argmax()] + e[h.argmax() + 1])
    m = ndi.binary_opening(fs < paper - delta, iterations=2)
    m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=3))
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sz = np.bincount(lab.ravel()); sz[0] = 0
    return np.isin(lab, np.where(sz >= 0.2 * sz.max())[0])

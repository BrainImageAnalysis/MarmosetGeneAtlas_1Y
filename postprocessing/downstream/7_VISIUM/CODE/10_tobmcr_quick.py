"""Step 1 of the AuA1 analysis: map Visium spots into BMCR with a direct landmark registration and compute rho for
the Figure 5 marker genes.

usage: python 10_tobmcr_quick.py --patch 3922_724_AuA1 --dir tobmcr_2026_similarity --tag similarity
       python 10_tobmcr_quick.py --patch 3922_724_AuA1 --dir tobmcr_2026_affine --tag affine --compare similarity
       (same for 3851_725_AuA1)
       visium_aua1_pipeline.ipynb runs it (Step 1) for both patches and both registrations.

Registration folders (made by hand in 3D Slicer, MMTD-01/spatial_only/<patch>/tobmcr_2026_<reg>/):
  Transform.h5 (ITK AffineTransform_double_3_3, maps FIXED = BMCR (LPS mm) -> MOVING = move.nii.gz (Visium lowres
  image, LPS = 0.25 x (row, col))), and the landmark files.
Chain for each spot: full-res px -> lowres px (tissue_lowres_scalef) -> move LPS (x 0.25) -> BMCR LPS mm (inverse of
  Transform.h5) -> BMCR voxel (affine of bmcr_backlit_ref_STD.nii.gz, identical to every bmcr_map / bmcr_img).
  Slicer's affine fitted in 3D to coplanar 2D landmarks is singular (rank 2); it is then used restricted to the plane
  through the BMCR landmarks, which equals a 2D affine fitted to the same landmark pairs.
Printed diagnostics: landmark residual in 2D (landmarks flattened onto their plane; Visium um), in-plane stretch
  factors (BMCR size / Visium size), anisotropy and shear, patch extent, shift relative to --compare.
Physical Visium scale: from the spot pitch (100 um), not spot_diameter_fullres (which is ~65 um incl. margin).
Rho: Spearman between Visium log-expression smoothed over spots (Gaussian sigma 100 um) and the ISH bmcr_map read at
  the spots (trilinear). --markers additionally scores per-cluster marker genes (not used for the AuA1 report).
Inputs besides the registration folder: the Space Ranger output of the patch (count matrix, spot positions, scale
  factors; located by vq_bmcr.Patch), bmcr_backlit_ref_STD.nii.gz in vq_common.PROJ, and bmcr_map.nii.gz of the ISH
  stacks in vq_common.GENE_ROOT.
Outputs: outputs/bmcr/<patch>/spots_bmcr_<tag>.csv (BMCR voxel coordinates bmcr_x, bmcr_y, bmcr_z of each in-tissue
  spot), figure_genes_rho_<tag>.csv. With --markers also marker_rows.csv (marker gene and ISH stack chosen for each
  cluster), clusters_markers.csv (cluster of each spot) and marker_genes_rho_<tag>.csv.
  The folder outputs/bmcr/<patch>/ is created if it does not exist.
"""
import argparse, json, os, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, h5py, nibabel as nib, scanpy as sc
from scipy.spatial import cKDTree
from scipy import sparse
from scipy.stats import spearmanr
import vq_common as v, vq_bmcr as vb

# ---------------- arguments and paths
ap = argparse.ArgumentParser()
ap.add_argument('--patch', default='3922_724_AuA1'); ap.add_argument('--tag', default='similarity')
ap.add_argument('--compare', nargs='*', default=[])
ap.add_argument('--dir', default='tobmcr_2026_similarity', help='registration folder inside the patch folder')
ap.add_argument('--markers', action='store_true', help='also rho for per-cluster marker genes (selection saved once per patch)')
args = ap.parse_args()
P = vb.Patch(args.patch); D = f'{P.dir}/{args.dir}/'; OUTD = f'{v.OUT}/bmcr/{P.name}/'
os.makedirs(OUTD, exist_ok=True)
REF = f'{v.PROJ}/bmcr_backlit_ref_STD.nii.gz'

# ---------------- Slicer transform: f2m maps fixed (BMCR, LPS mm) -> moving (Visium lowres image, LPS); m2f is its inverse
g = h5py.File(D + 'Transform.h5')['TransformGroup']['0']
par = g['TransformParameters'][()]; c = g['TransformFixedParameters'][()]
A = par[:9].reshape(3, 3); t = par[9:]
f2m = lambda X: (X - c) @ A.T + c + t
# fixed landmarks (N,3), their centroid _p0 and the unit normal _n of the plane through them
L0 = lambda fn: np.array([p['position'] for p in json.load(open(D + fn))['markups'][0]['controlPoints']])
_F = L0('bmcr_backlit_ref_STD-landmarks.mrk.json'); _p0 = _F.mean(0); _n = np.linalg.svd(_F - _p0)[2][2]
SINGULAR = np.linalg.svd(A)[1][-1] < 1e-9 * np.linalg.svd(A)[1][0]
if SINGULAR:
    # 3D affine fitted to coplanar 2D landmarks (moving z = 0 for all): rank 2, not invertible. Use it restricted to the
    # plane through the fixed landmarks: solve A[:2](X - c) + c[:2] + t[:2] = m and n.(X - p0) = 0.
    _S = np.vstack([A[:2], _n])
    m2f = lambda Y: np.linalg.solve(_S, np.c_[Y[:, :2] - c[:2] - t[:2] + A[:2] @ c, np.full(len(Y), _n @ _p0)].T).T
    print('transform is singular (3D affine from coplanar landmarks): using it on the landmark plane; '
          f'null direction {np.linalg.svd(A[:2])[2][2].round(3)}')
else:
    m2f = lambda Y: np.linalg.solve(A, (Y - c - t).T).T + c

# ---------------- registration diagnostics: landmark pairs by label (Fp fixed, Mp moving), residual, in-plane stretch
L = lambda fn: {p['label']: np.array(p['position']) for p in json.load(open(D + fn))['markups'][0]['controlPoints']}
F = L('bmcr_backlit_ref_STD-landmarks.mrk.json'); M = L('move-landmarks.mrk.json'); k = sorted(set(F) & set(M))
Fp = np.array([F[i] for i in k]); Mp = np.array([M[i] for i in k])
sv = np.linalg.svd(A)[1]
# in-plane part: how the Visium image plane (move x,y) is stretched in BMCR: columns 0,1 of A^-1, in mm per move unit
Ai = (np.linalg.solve(np.vstack([A[:2], _n]), np.c_[np.eye(2), np.zeros((2, 1))].T) if SINGULAR else np.linalg.inv(A)[:, :2])
u, sv2, vt = np.linalg.svd(Ai)
ang = np.degrees(np.arccos(abs(Ai[:, 0] @ Ai[:, 1]) / np.linalg.norm(Ai[:, 0]) / np.linalg.norm(Ai[:, 1])))
um_per_move = P.um_per_fullres() / P.scalefactors()['tissue_lowres_scalef'] / P.move_spacing   # Visium um per move unit
Fflat = Fp - np.outer((Fp - _p0) @ _n, _n)          # landmarks on their plane: 2D residual, off-plane scatter ignored
res_um = np.linalg.norm((f2m(Fflat) - Mp)[:, :2], axis=1) * um_per_move           # residual, Visium physical um
print(f'{len(k)} landmarks; 2D residual (Visium um) median {np.median(res_um):.0f}, RMS {np.sqrt((res_um**2).mean()):.0f}, '
      f'max {res_um.max():.0f}')
print(f'in-plane: stretch factors (BMCR/Visium) {(sv2 * 1000 / um_per_move).round(3)}, anisotropy {sv2[0] / sv2[1]:.3f}, '
      f'angle between image axes in BMCR {ang:.1f} deg (90 = no shear)')

# ---------------- spots -> BMCR
ad = sc.read_10x_h5(P.h5); ad.var_names_make_unique(); ad.obs = ad.obs.join(P.positions()); ad = ad[ad.obs.in_tissue == 1].copy()
s = P.scalefactors()['tissue_lowres_scalef']
mv = np.c_[ad.obs.pxl_row * s * P.move_spacing, ad.obs.pxl_col * s * P.move_spacing, np.zeros(len(ad))]
Fx = m2f(mv)
aff = nib.load(REF).affine
# BMCR LPS mm -> RAS mm (x and y negated) -> BMCR voxel (inverse of the NIfTI affine)
B = (np.linalg.inv(aff) @ np.c_[-Fx[:, 0], -Fx[:, 1], Fx[:, 2], np.ones(len(Fx))].T).T[:, :3]
pd.DataFrame(B, index=ad.obs_names, columns=['bmcr_x', 'bmcr_y', 'bmcr_z']).to_csv(f'{OUTD}spots_bmcr_{args.tag}.csv')
inside = np.all((B >= 0) & (B <= np.array(vb.BMCR_SHAPE) - 1), 1)
print(f'BMCR x {B[:, 0].min():.1f}-{B[:, 0].max():.1f}, y {B[:, 1].min():.2f}-{B[:, 1].max():.2f}, '
      f'z {B[:, 2].min():.1f}-{B[:, 2].max():.1f}; spots outside grid {(~inside).sum()}')
ext = lambda X: np.ptp(X[:, [0, 2]], 0) * 0.1          # extent along BMCR x and z; voxels x 0.1 = mm
print(f'patch extent in BMCR (x, z mm): {ext(B).round(2)}')
for tag in args.compare:
    try:
        Bc = pd.read_csv(f'{OUTD}spots_bmcr_{tag}.csv', index_col=0).loc[ad.obs_names].to_numpy()
        d = np.linalg.norm(B - Bc, axis=1) * 100          # distance between the two positions of a spot; voxels x 100 = um
        print(f'vs {tag}: spot shift median {np.median(d):.0f} um (5-95 % {np.percentile(d, 5):.0f}-{np.percentile(d, 95):.0f}); '
              f'mean shift (x,y,z voxels) {(B - Bc).mean(0).round(2)}; {tag} extent {ext(Bc).round(2)}')
    except FileNotFoundError:
        pass

# ---------------- figure-gene rho
# log-normalised expression; W = row-normalised Gaussian weights between spots (sigma 100 um, pairs within 300 um),
# with the spot centres in um from the spot pitch
sc.pp.normalize_total(ad); sc.pp.log1p(ad); X = ad.X.tocsc()
um = P.um_per_fullres(); Pt = np.c_[ad.obs.pxl_row, ad.obs.pxl_col] * um
pr = cKDTree(Pt).query_pairs(300, output_type='ndarray'); n = len(Pt)
ii = np.r_[pr[:, 0], pr[:, 1], np.arange(n)]; jj = np.r_[pr[:, 1], pr[:, 0], np.arange(n)]
W = sparse.csr_matrix((np.exp(-((Pt[ii] - Pt[jj]) ** 2).sum(1) / (2 * 100.0 ** 2)), (ii, jj)), shape=(n, n))
W = sparse.diags(1 / np.asarray(W.sum(1)).ravel()) @ W
# sets of spot positions that are scored: spots_bmcr.csv if present, the tags of --compare, and this registration
SETS = {}
import os
if os.path.exists(f'{OUTD}spots_bmcr.csv'):      # optional: positions via the subject registration + R08_0478 warp (vq_bmcr)
    SETS['subject+warp'] = pd.read_csv(f'{OUTD}spots_bmcr.csv', index_col=0).loc[ad.obs_names][['bmcr_x', 'bmcr_y', 'bmcr_z']].to_numpy()
for tag in args.compare:
    try:
        SETS[tag] = pd.read_csv(f'{OUTD}spots_bmcr_{tag}.csv', index_col=0).loc[ad.obs_names].to_numpy()
    except FileNotFoundError:
        pass
SETS[args.tag] = B
# (Visium gene, ISH stack folder in vq_common.GENE_ROOT)
GENES = [('PRKCD', 'PRKCD_1Y_383-7'), ('CPLX3', 'CPLX3_1Y_451-7'), ('ETV1', 'ETV1_1Y_329-11'), ('PVALB', 'PVALB_1Y_383-4'),
         ('PDE10A', 'PDE10A_1Y_329-7'), ('CRYAB', 'CRYAB_1Y_465-5'), ('NR4A2', 'NR4A2_1Y_469-4')]
rows = []
for gname, gid in GENES:
    vol = vb.load_bmcr_map(f'{v.GENE_ROOT}/{gid}'); x = W @ X[:, ad.var_names.get_loc(gname)].toarray().ravel()
    r = dict(gene=gname)
    for lab, Bs in SETS.items():
        y = vb.sample_trilinear(vol, Bs); ok = np.isfinite(y)
        r[f'rho_{lab}'] = spearmanr(x[ok], y[ok])[0]
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(f'{OUTD}figure_genes_rho_{args.tag}.csv', index=False)
print(R.round(2).to_string(index=False))
print('median', R.drop(columns='gene').median().round(2).to_dict())


# ---------------- per-cluster marker genes (optional)
if args.markers:
    import os
    sel_f = f'{OUTD}marker_rows.csv'; cl_f = f'{OUTD}clusters_markers.csv'
    if not os.path.exists(sel_f):
        # cluster with the settings of 01; per cluster, the top-ranked marker (rank <= 100, logFC > 0, distinct genes)
        # that has an ISH stack in BMCR. Chosen by marker rank only (not by agreement with ISH). If a gene has several
        # stacks, the one with the most ISH signal at the spots (SD of bmcr_map, a property of the ISH alone) is used.
        a2 = ad.copy()
        sc.pp.highly_variable_genes(a2, flavor='seurat', n_top_genes=2000)
        sc.pp.pca(a2, n_comps=50, svd_solver='covariance_eigh', random_state=0); sc.pp.neighbors(a2, random_state=0)
        sc.tl.leiden(a2, key_added='clusters', flavor='leidenalg', n_iterations=-1, resolution=1.1, random_state=0)
        sc.tl.rank_genes_groups(a2, 'clusters', method='t-test')
        a2.obs[['clusters']].to_csv(cl_f)
        stacks = {}
        for d in vb.bmcr_gene_dirs():
            stacks.setdefault(os.path.basename(d).split('_1Y_')[0].upper(), []).append(d)
        rg = a2.uns['rank_genes_groups']; used = set(); sel = []
        for cl in a2.obs['clusters'].cat.categories:
            for r_, (gname, lfc) in enumerate(zip(rg['names'][cl][:100], rg['logfoldchanges'][cl][:100])):
                if lfc <= 0 or gname.upper() in used or gname.upper() not in stacks:
                    continue
                sds = [np.nanstd(vb.sample_trilinear(vb.load_bmcr_map(d), B)) for d in stacks[gname.upper()]]
                sel.append(dict(cluster=int(cl), gene=gname, marker_rank=r_ + 1,
                                ish_id=os.path.basename(stacks[gname.upper()][int(np.argmax(sds))])))
                used.add(gname.upper()); break
        pd.DataFrame(sel).to_csv(sel_f, index=False)
        print(f'marker selection saved: {sel_f}')
    SEL = pd.read_csv(sel_f)
    rows = []
    for rr in SEL.itertuples():
        vol = vb.load_bmcr_map(f'{v.GENE_ROOT}/{rr.ish_id}'); x = W @ X[:, ad.var_names.get_loc(rr.gene)].toarray().ravel()
        r = dict(cluster=rr.cluster, gene=rr.gene, marker_rank=rr.marker_rank, ish_id=rr.ish_id)
        for lab, Bs in SETS.items():
            if lab == 'subject+warp':
                continue
            y = vb.sample_trilinear(vol, Bs); ok = np.isfinite(y)
            r[f'rho_{lab}'] = spearmanr(x[ok], y[ok])[0] if np.nanstd(y) > 0 else np.nan
        rows.append(r)
    R2 = pd.DataFrame(rows); R2.to_csv(f'{OUTD}marker_genes_rho_{args.tag}.csv', index=False)
    print('per-cluster marker genes:'); print(R2.drop(columns='ish_id').round(2).to_string(index=False))
    print('median', R2.filter(like='rho_').median().round(2).to_dict())

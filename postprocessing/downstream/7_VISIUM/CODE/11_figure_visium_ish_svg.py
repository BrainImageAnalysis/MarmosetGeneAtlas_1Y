"""Publication figure: Visium vs ISH for a patch (default 3922) (direct BMCR registration), as SVG.

usage: python 11_figure_visium_ish_svg.py --patch 3922_724_AuA1 --spots spots_bmcr_similarity.csv \
           --rho figure_genes_rho_similarity.csv --out aua1/fig_main_visium_ish_3922_724_AuA1_similarity
       (inputs from 10_tobmcr_quick.py; for 3922 the clusters come from 01_visium_clusters.py, for other patches
        they are recomputed with the same settings and each gene is shown with the cluster where it is most enriched)
       --rows marker_genes_rho_<tag>.csv (patches other than 3922; written by 10_tobmcr_quick.py --markers together with
        clusters_markers.csv): one row per cluster marker gene in place of the seven figure genes
       visium_aua1_pipeline.ipynb runs it (Step 5) for both patches and both registrations.

Inputs: outputs/bmcr/<patch>/<spots> and <rho> (10_tobmcr_quick.py), outputs/visium_3922_processed.h5ad
(01_visium_clusters.py; patch 3922 only), spatial/tissue_hires_image.png of the patch (H&E), and bmcr_img.nii.gz and
bmcr_map.nii.gz of each ISH stack in vq_common.GENE_ROOT.

Layout: one row per gene; columns = Visium cluster (one colour) on the H&E |
Visium expression (log-normalised, 'jet') | ISH bmcr_img crop | ISH bmcr_map crop (grayscale).
Print specs: <= 180 mm wide and <= 240 mm tall (fits an A4 page); Arial 6-8 pt; text kept as editable <text> elements (svg.fonttype 'none');
line widths 0.5-1.5 pt; bitmap content (H&E, ISH crops, spot scatter) embedded as images so the SVG stays light.
Arial is not installed on this machine, so text is laid out with Liberation Sans (metric-compatible) and the SVG
font-family is rewritten to Arial.
All explanation lives in the caption (manuscript_text/visium_concordance_aua1.tex); the figure has labels only.
Spots are drawn enlarged to 85 um (true diameter 55 um, pitch 100 um) on an H&E lightened by vq_aua1.HE_FADE (10 %) towards white; cluster colours = vivid tab10 (same hues as published); rows in
ascending cluster order, for visibility; scale bars use the 100 um spot pitch.
Outputs: figures/<out>.svg (+ .png preview); for patches other than 3922 also
         outputs/bmcr/<patch>/clusters_figure.csv (cluster of each spot)
"""
import argparse, re, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, nibabel as nib, anndata as an
from PIL import Image
from scipy.spatial import ConvexHull
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import vq_common as v, vq_bmcr as vb, vq_aua1 as va

# ---------------- arguments and print style
ap = argparse.ArgumentParser()
ap.add_argument('--spots', default='spots_bmcr_affine2d.csv')
ap.add_argument('--rho', default='figure_genes_rho_affine.csv')
ap.add_argument('--out', default='figure_visium_vs_ish_bmcr_3922_affine2d')
ap.add_argument('--patch', default='3922_724_AuA1')
ap.add_argument('--he-fade', type=float, default=None, help='blend the H&E with white (0 = original, 1 = white); default vq_aua1.HE_FADE (0.10)')
ap.add_argument('--spot-um', type=float, default=85.0, help='drawn spot diameter in um (true Visium spot = 55; 85 for visibility, spots 100 um apart)')
ap.add_argument('--rows', default=None, help='marker_genes_rho_*.csv from 10 --markers: rows = per-cluster marker genes')
args = ap.parse_args()

MM = 1 / 25.4
plt.rcParams.update({
    'svg.fonttype': 'none', 'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial'],
    'font.size': 7, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'lines.linewidth': 0.75, 'patch.linewidth': 0.5, 'image.interpolation': 'nearest'})

# ---------------- rows of the figure and clusters of the spots
P = vb.Patch(args.patch)
ROWS = [  # (gene, reproduced cluster, published cluster, ISH stack)
    ('PRKCD', 0, 0, 'PRKCD_1Y_383-7'), ('CPLX3', 1, 1, 'CPLX3_1Y_451-7'), ('ETV1', 2, 2, 'ETV1_1Y_329-11'),
    ('PVALB', 3, 3, 'PVALB_1Y_383-4'), ('PDE10A', 4, 4, 'PDE10A_1Y_329-7'), ('CRYAB', 6, 6, 'CRYAB_1Y_465-5'),
    ('NR4A2', 8, 9, 'NR4A2_1Y_469-4')]
TAB = plt.get_cmap('tab10').colors
RHO = pd.read_csv(f'{v.OUT}/bmcr/{P.name}/{args.rho}').set_index('gene') if not args.rows else None

if P.name.startswith('3922'):
    ad = an.read_h5ad(f'{v.OUT}/visium_3922_processed.h5ad'); ad = ad[ad.obs.in_tissue == 1]
else:
    # other patches: cluster with the settings of 01; each figure gene is shown with the cluster where its mean
    # expression is highest (cluster numbers are this patch's own)
    import scanpy as sc
    ad = sc.read_10x_h5(P.h5); ad.var_names_make_unique(); ad.obs = ad.obs.join(P.positions()); ad = ad[ad.obs.in_tissue == 1].copy()
    sc.pp.normalize_total(ad); sc.pp.log1p(ad)
    sc.pp.highly_variable_genes(ad, flavor='seurat', n_top_genes=2000)
    sc.pp.pca(ad, n_comps=50, svd_solver='covariance_eigh', random_state=0); sc.pp.neighbors(ad, random_state=0)
    sc.tl.leiden(ad, key_added='clusters', flavor='leidenalg', n_iterations=-1, resolution=1.1, random_state=0)
    cl_ = ad.obs['clusters'].astype(int).to_numpy()
    if args.rows:
        _cf = pd.read_csv(f'{v.OUT}/bmcr/{P.name}/clusters_markers.csv', index_col=0)
        assert (_cf.loc[ad.obs_names, 'clusters'].to_numpy() == cl_).all(), 'clustering differs from 10 --markers'
        _R = pd.read_csv(f'{v.OUT}/bmcr/{P.name}/{args.rows}')
        ROWS = [(r.gene, int(r.cluster), int(r.cluster), r.ish_id) for r in _R.itertuples()]
        RHO = _R.set_index('gene')
    else:
      ROWS = [(g, int(pd.Series(np.asarray(ad[:, g].X.todense()).ravel()).groupby(cl_).mean().idxmax()), None, gid)
            for g, _, _, gid in ROWS]
      ROWS = [(g, c, c, gid) for g, c, _, gid in ROWS]
    ad.obs[['clusters']].to_csv(f'{v.OUT}/bmcr/{P.name}/clusters_figure.csv')
    print('gene -> cluster:', [(g, c) for g, c, _, _ in ROWS])
ROWS = sorted(ROWS, key=lambda r: r[2])                            # ascending cluster number, cluster 0 on top

# ---------------- H&E image, spot positions and the BMCR window of the patch
rho_col = [c for c in RHO.columns if c.startswith('rho_') and 'subject' not in c][-1]
sf = P.scalefactors(); hs = sf['tissue_hires_scalef']
hires = np.asarray(Image.open(P.visium + 'spatial/tissue_hires_image.png').convert('RGB')).astype(float)
fade = va.HE_FADE if args.he_fade is None else args.he_fade
hires = (hires * (1 - fade) + 255 * fade).astype(np.uint8)     # lightened H&E background
xy = ad.obs[['pxl_col', 'pxl_row']].to_numpy() * hs              # spot centres in hires image pixels (x, y)
spot_r_px = args.spot_um / 2 / P.um_per_fullres() * hs           # drawn spot radius (hires px)
B = pd.read_csv(f'{v.OUT}/bmcr/{P.name}/{args.spots}', index_col=0).loc[ad.obs_names][['bmcr_x', 'bmcr_y', 'bmcr_z']].to_numpy()
# B: BMCR voxel coordinates of the spots. Y: coronal slice shown. Window: x and z extent of the spots + 10 voxels (1 mm).
Y = int(round(np.median(B[:, 1]))); m = 10
x0, x1 = max(int(np.floor(B[:, 0].min())) - m, 0), min(int(np.ceil(B[:, 0].max())) + m, 255)
z0, z1 = max(int(np.floor(B[:, 2].min())) - m, 0), min(int(np.ceil(B[:, 2].max())) + m, 229)
# least-squares affine from H&E image coordinates to crop coordinates (column, row); a negative determinant means the
# two have opposite handedness, and the ISH crops are then mirrored left-right
_A = np.linalg.lstsq(np.c_[xy, np.ones(len(xy))], np.c_[B[:, 0] - x0, (z1 - z0) - (B[:, 2] - z0)], rcond=None)[0][:2]
mirror = np.linalg.det(_A) < 0


def crop(vol):
    """Coronal slice Y of a BMCR volume, cut to x0..x1 and z0..z1 and shown as np.rot90(vol[x, Y, z]): row = z1 - z,
    column = x - x0 (mirrored left-right if `mirror`)."""
    a = np.rot90(vol[x0:x1 + 1, Y, z0:z1 + 1])
    return np.fliplr(a) if mirror else a


def to_disp(x, z):
    """BMCR voxel (x, z) -> (row, column) in the array returned by crop()."""
    nz, nx = z1 - z0 + 1, x1 - x0 + 1
    return nz - 1 - (z - z0), (nx - 1 - (x - x0)) if mirror else (x - x0)


# outline of the patch on the ISH panels: convex hull of the spots in BMCR (x, z)
hull = ConvexHull(B[:, [0, 2]]); hv = np.r_[hull.vertices, hull.vertices[0]]
hr, hc = to_disp(B[hv, 0], B[hv, 2])
pad = 40
xl = (xy[:, 0].min() - pad, xy[:, 0].max() + pad); yl = (xy[:, 1].max() + pad, xy[:, 1].min() - pad)

# ---------------- layout (inches): 4 equal square-ish panels per row + a thin colorbar after column 2
W = 180 * MM; n = len(ROWS)
left, right, top, bot = 4 * MM, 2 * MM, 9 * MM, 3 * MM
gap, cbw, cbgap, rowgap = 2.5 * MM, 1.6 * MM, 0.8 * MM, 4.2 * MM
# panel size: fill 180 mm width, but keep the whole figure <= 240 mm tall (fits an A4 page with caption room)
aspect = (yl[0] - yl[1]) / (xl[1] - xl[0])
pw = (W - left - right - 3 * gap - cbw - cbgap - 5 * MM) / 4           # 5 mm for colorbar tick labels
HMAX = 240 * MM
if top + bot + n * pw * aspect + (n - 1) * rowgap > HMAX:
    pw = (HMAX - top - bot - (n - 1) * rowgap) / n / aspect
    W = left + right + 4 * pw + 3 * gap + cbw + cbgap + 5 * MM
ph = pw * aspect
H = top + bot + n * ph + (n - 1) * rowgap


def _widen(lo, hi, want, nmax):
    """Grow [lo, hi] (inclusive voxel range) to `want` voxels, centred, kept inside 0..nmax-1."""
    extra = want - (hi - lo + 1); lo -= extra // 2; hi += extra - extra // 2
    if lo < 0: hi -= lo; lo = 0
    if hi > nmax - 1: lo -= hi - (nmax - 1); hi = nmax - 1
    return max(lo, 0), hi


# ISH crop window with the same aspect as the panel, so voxels stay square (no stretching)
nx, nz = x1 - x0 + 1, z1 - z0 + 1
if nz / nx > aspect:
    x0, x1 = _widen(x0, x1, int(round(nz / aspect)), 256)
else:
    z0, z1 = _widen(z0, z1, int(round(nx * aspect)), 230)
_A = np.linalg.lstsq(np.c_[xy, np.ones(len(xy))], np.c_[B[:, 0] - x0, (z1 - z0) - (B[:, 2] - z0)], rcond=None)[0][:2]
mirror = np.linalg.det(_A) < 0
hr, hc = to_disp(B[hv, 0], B[hv, 2])
fig = plt.figure(figsize=(W, H))


def ax_at(x, yrow, w=None):
    """Axes of figure row `yrow` (0 = top) with its left edge at x (inches) and width w (default: panel width pw)."""
    y = H - top - (yrow + 1) * ph - yrow * rowgap
    return fig.add_axes([x / W, y / H, (w or pw) / W, ph / H])


# left edges of the four columns (inches)
xs = [left, left + pw + gap, left + 2 * pw + 2 * gap + cbw + cbgap + 5 * MM, left + 3 * pw + 3 * gap + cbw + cbgap + 5 * MM]
# marker size: spot diameter in points for the axis scale
pts_per_px = (pw * 72) / (xl[1] - xl[0])
s_spot = (2 * spot_r_px * pts_per_px) ** 2

# ---------------- one row per gene: cluster on H&E | Visium expression (+ colorbar) | ISH image | ISH map
for r, (g, cl, pub, gid) in enumerate(ROWS):
    a0, a1, a2, a3 = (ax_at(xs[c], r) for c in range(4))
    cax = ax_at(xs[1] + pw + cbgap, r, cbw)
    inc = (ad.obs['clusters'].astype(int) == cl).to_numpy()
    col = va.cluster_colour(pub, published=P.name.startswith('3922'))   # vivid tab10 (no gray for other patches)
    a0.imshow(hires); a0.scatter(xy[inc, 0], xy[inc, 1], s=s_spot, color=col, lw=0, rasterized=True)
    expr = np.asarray(ad[:, g].X.todense()).ravel()
    a1.imshow(hires); sc_ = a1.scatter(xy[:, 0], xy[:, 1], c=expr, cmap='jet', s=s_spot, lw=0, rasterized=True)
    cb = fig.colorbar(sc_, cax=cax); cb.outline.set_linewidth(0.5); cb.ax.tick_params(labelsize=6, width=0.5, length=1.5, pad=1)
    cb.locator = matplotlib.ticker.MaxNLocator(3); cb.update_ticks()
    for a in (a0, a1):
        a.set_xlim(*xl); a.set_ylim(*yl)
    img = np.asarray(nib.load(f'{v.GENE_ROOT}/{gid}/bmcr_img.nii.gz').dataobj)
    img = np.stack([img[k] for k in img.dtype.names], -1) if img.dtype.names else img
    mp = vb.load_bmcr_map(f'{v.GENE_ROOT}/{gid}')
    a2.imshow(crop(img)); a3.imshow(crop(mp), cmap='gray', vmin=0, vmax=1)
    a2.plot(hc, hr, ls=(0, (3, 2)), color='k', lw=0.75); a3.plot(hc, hr, ls=(0, (3, 2)), color='orange', lw=0.75)
    for a in (a2, a3):
        a.set_xlim(-0.5, x1 - x0 + 0.5); a.set_ylim(z1 - z0 + 0.5, -0.5)
        a.set_aspect('equal')
    a0.set_title(f'cluster {pub}', fontsize=7, loc='left', pad=2)
    a1.set_title(g.lower(), fontsize=7, style='italic', loc='left', pad=2)
    a2.set_title(g.lower(), fontsize=7, style='italic', loc='left', pad=2)
    a3.set_title(f'ρ = {RHO.loc[g, rho_col]:.2f}', fontsize=7, loc='left', pad=2)
    for a in (a0, a1, a2, a3):
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_linewidth(0.5)
    if r == n - 1:                                         # 1 mm scale bars
        um_px = P.um_per_fullres() / hs
        a0.plot([xl[0] + 15, xl[0] + 15 + 1000 / um_px], [yl[0] - 15] * 2, 'k-', lw=1.5, solid_capstyle='butt')
        a0.text(xl[0] + 15, yl[0] - 15 - 0.04 * (yl[0] - yl[1]), '1 mm', fontsize=6, va='bottom')
        a3.plot([2, 12], [z1 - z0 - 3] * 2, 'w-', lw=1.5, solid_capstyle='butt')
        a3.text(2, z1 - z0 - 3 - 0.04 * (z1 - z0), '1 mm', color='w', fontsize=6, va='bottom')
fig.text(xs[0] / W, 1 - 2 * MM / H, 'Visium', fontsize=8, weight='bold', va='top')
fig.text(xs[2] / W, 1 - 2 * MM / H, 'ISH atlas (BMCR)', fontsize=8, weight='bold', va='top')

# ---------------- save; the font name in the SVG is rewritten to Arial
svg = f'{v.FIG}/{args.out}.svg'
fig.savefig(svg, dpi=300); fig.savefig(f'{v.FIG}/{args.out}.png', dpi=300)
s = open(svg).read()
s = re.sub(r"font-family:\s*'?Liberation Sans'?", "font-family: Arial", s)
s = re.sub(r"'Liberation Sans'", "Arial", s).replace('Liberation Sans', 'Arial')
open(svg, 'w').write(s)
print(f'{svg}: {W / MM:.0f} x {H / MM:.0f} mm, BMCR y={Y}, mirror={mirror}; text elements: {s.count("<text")}; '
      f'fonts: {sorted(set(re.findall(r"font-family: ?([^;\"]+)", s)))}')

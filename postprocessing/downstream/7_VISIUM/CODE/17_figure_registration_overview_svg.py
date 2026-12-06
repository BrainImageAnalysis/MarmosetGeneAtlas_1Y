"""Top panel for the main Visium figure (patch 3922): clusters, the BMCR reference section, and the registration.

usage: python 17_figure_registration_overview_svg.py [--reg similarity]
       visium_aua1_pipeline.ipynb runs it after the figures of Step 5.

Inputs: outputs/visium_3922_processed.h5ad (01_visium_clusters.py), outputs/bmcr/3922_724_AuA1/spots_bmcr_<reg>.csv
(10_tobmcr_quick.py), Transform.h5 and the two landmark files of the registration folder tobmcr_2026_<reg>,
bmcr_backlit_ref_STD.nii.gz, spatial/tissue_hires_image.png of the patch (H&E), and the main figure SVG written by
11_figure_visium_ish_svg.py (run that script first).

Layout:
  a  Visium section on its H&E image, all clusters coloured. The seven clusters of the main figure use the same
     colours as their rows there (vq_aua1.cluster_colour by published number); the three clusters not shown in the
     main figure (no published number to map to) get the remaining tab10 colours (brown, dark gray, olive); the
     legend shows them as '–'.
  b  The BMCR coronal section on which the Visium section was registered: bmcr_backlit_ref_STD.nii.gz (the FIXED image
     of the Slicer landmark registration), slice at the median BMCR y of the registered spots. The rectangle marks the
     area enlarged in c.
  c  The registered Visium spots on that section, with the landmark pairs: BMCR landmarks (+) and the Visium landmarks
     mapped through the registration (x), joined by a line (residual).
Display orientation of b and c: np.rot90(vol[x, y, z]) as in the main figure (no mirroring needed for 3922).
Width: exactly that of figures/aua1/fig_main_visium_ish_3922_724_AuA1_similarity.svg (read from the file), so the two
can be stacked. Arial 6-8 pt as editable <text> (no per-letter spans), line widths 0.5-1.5 pt, labels only (the
explanation goes in the caption).
Outputs: figures/aua1/fig_main_registration_overview_3922_724_AuA1_<reg>.svg (+ .png preview)
"""
import argparse, json, re, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, nibabel as nib, anndata as an, h5py
from PIL import Image
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import vq_common as v, vq_bmcr as vb, vq_aua1 as va

ap = argparse.ArgumentParser(); ap.add_argument('--reg', default='similarity'); args = ap.parse_args()
MM = 1 / 25.4
plt.rcParams.update({'svg.fonttype': 'none', 'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial'],
                     'font.size': 7, 'axes.linewidth': 0.5})
PATCH = '3922_724_AuA1'
P = vb.Patch(PATCH)
REF = f'{v.PROJ}/bmcr_backlit_ref_STD.nii.gz'                     # fixed image of the Visium -> BMCR registrations
MAIN_SVG = f'{va.FIG_A}/fig_main_visium_ish_3922_724_AuA1_similarity.svg'
W_PT = float(re.search(r'<svg[^>]*width="([\d.]+)pt"', open(MAIN_SVG).read()).group(1))   # match the main figure width
SPOT_UM = 85.0                                                     # drawn spot diameter, as in the main figure

# ---------------- clusters and colours
REPRO_TO_PUB = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 6: 6, 8: 9}         # reproduced -> published number (main figure rows)
EXTRA = {5: '#8c564b', 7: '#4d4d4d', 9: '#bcbd22'}               # remaining clusters: tab10 brown, dark gray, olive (as is;
#                                                                  'vivid' would turn gray red and brown near-red)
ad = an.read_h5ad(f'{v.OUT}/visium_3922_processed.h5ad'); ad = ad[ad.obs.in_tissue == 1]
cl = ad.obs['clusters'].astype(int).to_numpy()
colour = {r: va.cluster_colour(p) for r, p in REPRO_TO_PUB.items()}
colour.update(EXTRA)

# ---------------- Visium image (panel a)
sf = P.scalefactors(); hs = sf['tissue_hires_scalef']
he = np.asarray(Image.open(P.visium + 'spatial/tissue_hires_image.png').convert('RGB')).astype(float)
he = (he * (1 - va.HE_FADE) + 255 * va.HE_FADE).astype(np.uint8)
xy = ad.obs[['pxl_col', 'pxl_row']].to_numpy() * hs
pad = 40
axl = (xy[:, 0].min() - pad, xy[:, 0].max() + pad); ayl = (xy[:, 1].max() + pad, xy[:, 1].min() - pad)

# ---------------- BMCR reference section and registered spots (panels b, c)
ref = np.asarray(nib.load(REF).dataobj).astype(float); aff = nib.load(REF).affine
B = va.spots_bmcr(PATCH, args.reg).loc[ad.obs_names][['bmcr_x', 'bmcr_y', 'bmcr_z']].to_numpy()
Y = int(round(np.median(B[:, 1])))
sl = np.rot90(ref[:, Y, :]); nz = sl.shape[0]                      # displayed row = nz - 1 - z, column = x
lo, hi = np.percentile(sl[sl > 0], [1, 99.5])
to_rc = lambda X: (nz - 1 - X[:, 2], X[:, 0])                        # BMCR voxel (x, y, z) -> displayed (row, col)

# landmarks: BMCR (fixed, LPS mm) -> voxel; Visium (move) -> BMCR through the inverse of the saved transform
D = f'{P.dir}/tobmcr_2026_{args.reg}/'
L = lambda fn: {q['label']: np.array(q['position']) for q in json.load(open(D + fn))['markups'][0]['controlPoints']}
F = L('bmcr_backlit_ref_STD-landmarks.mrk.json'); M = L('move-landmarks.mrk.json'); k = sorted(set(F) & set(M))
F = np.array([F[i] for i in k]); M = np.array([M[i] for i in k])
g = h5py.File(D + 'Transform.h5')['TransformGroup']['0']
par = g['TransformParameters'][()]; c = g['TransformFixedParameters'][()]; A = par[:9].reshape(3, 3); t = par[9:]
if args.reg == 'similarity':
    Mf = np.linalg.solve(A, (M - c - t).T).T + c
else:                                                              # singular 3D affine: use it on the landmark plane
    p0 = F.mean(0); n = np.linalg.svd(F - p0)[2][2]
    Mf = np.linalg.solve(np.vstack([A[:2], n]), np.c_[M[:, :2] - c[:2] - t[:2] + A[:2] @ c, np.full(len(M), n @ p0)].T).T
lps2vox = lambda X: (np.linalg.inv(aff) @ np.c_[-X[:, 0], -X[:, 1], X[:, 2], np.ones(len(X))].T).T[:, :3]
Fv, Mv = lps2vox(F), lps2vox(Mf)

# crop for panel c: patch extent + margin, square
r_, c_ = to_rc(B); m = 8
lr, lc = to_rc(np.vstack([Fv, Mv]))                                  # include every landmark in the crop
allr, allc = np.r_[r_, lr], np.r_[c_, lc]
cr = (allr.min() - m, allr.max() + m); cc = (allc.min() - m, allc.max() + m)
half = max(cr[1] - cr[0], cc[1] - cc[0]) / 2; rc0, cc0 = np.mean(cr), np.mean(cc)
cr = (rc0 - half, rc0 + half); cc = (cc0 - half, cc0 + half)

# ---------------- layout (inches)
W = W_PT / 72
left, gap, top, bot = 3 * MM, 3 * MM, 6 * MM, 13 * MM
pa = (W - left - 2 * gap - 1 * MM) / (1 + sl.shape[1] / sl.shape[0] + 1)          # panel heights equal; widths by aspect
wa = pa * (axl[1] - axl[0]) / (ayl[0] - ayl[1]); wb = pa * sl.shape[1] / sl.shape[0]; wc = pa
scale = (W - left - 2 * gap - 1 * MM) / (wa + wb + wc); wa, wb, wc, pa = wa * scale, wb * scale, wc * scale, pa * scale
H = top + pa + bot
fig = plt.figure(figsize=(W, H))
axa = fig.add_axes([left / W, bot / H, wa / W, pa / H])
axb = fig.add_axes([(left + wa + gap) / W, bot / H, wb / W, pa / H])
axc = fig.add_axes([(left + wa + wb + 2 * gap) / W, bot / H, wc / W, pa / H])

# a: clusters on the H&E
axa.imshow(he)
s_spot = (SPOT_UM / P.um_per_fullres() * hs * (wa * 72) / (axl[1] - axl[0])) ** 2
for r in sorted(colour):
    mm_ = cl == r
    axa.scatter(xy[mm_, 0], xy[mm_, 1], s=s_spot, color=colour[r], lw=0, rasterized=True)
axa.set_xlim(*axl); axa.set_ylim(*ayl)
um_px = P.um_per_fullres() / hs
yb = ayl[0] + 0.035 * (ayl[0] - ayl[1])                             # scale bar just below the image (y inverted)
axa.plot([axl[0], axl[0] + 1000 / um_px], [yb] * 2, 'k-', lw=1.5, solid_capstyle='butt', clip_on=False)
axa.text(axl[0] + 1000 / um_px + 15, yb, '1 mm', fontsize=6, va='center', clip_on=False)

# b: whole BMCR coronal section (fixed image) with the crop of c
axb.imshow(sl, cmap='gray', vmin=lo, vmax=hi)
axb.add_patch(Rectangle((cc[0], cr[0]), cc[1] - cc[0], cr[1] - cr[0], fill=False, ec='k', lw=0.75))
axb.plot([8, 18], [nz - 8] * 2, 'k-', lw=1.5, solid_capstyle='butt')          # 1 mm = 10 voxels
axb.text(20, nz - 8, '1 mm', fontsize=6, va='center')

# c: registered spots and landmark pairs on the reference
axc.imshow(sl, cmap='gray', vmin=lo, vmax=hi)
pts_per_vox = (wc * 72) / (cc[1] - cc[0])
axc.scatter(c_, r_, s=(0.7 * pts_per_vox) ** 2, color='#eb6834', alpha=0.45, lw=0,
            rasterized=True)                     # spots: 55 um x ~1.25 (BMCR/Visium scale) ~ 0.7 voxel diameter
fr, fc = to_rc(Fv); mr, mc = to_rc(Mv)
for i in range(len(k)):
    axc.plot([fc[i], mc[i]], [fr[i], mr[i]], color='#d4b000', lw=0.75)
axc.scatter(fc, fr, marker='+', s=30, color='#00b000', lw=1.0, zorder=4)
axc.scatter(mc, mr, marker='x', s=22, color='#d000d0', lw=1.0, zorder=4)
axc.set_xlim(*cc); axc.set_ylim(cr[1], cr[0])
ybc = cr[1] + 0.035 * (cr[1] - cr[0])                              # scale bar just below the image
axc.plot([cc[0], cc[0] + 10], [ybc] * 2, 'k-', lw=1.5, solid_capstyle='butt', clip_on=False)   # 10 voxels = 1 mm
axc.text(cc[0] + 11.5, ybc, '1 mm', fontsize=6, va='center', clip_on=False)

for a in (axa, axb, axc):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_linewidth(0.5)
# panel headers (labels only)
for a, w_, txt in ((axa, wa, 'Visium'), (axb, wb, 'BMCR backlit reference'), (axc, wc, 'Visium registered to BMCR')):
    fig.text(a.get_position().x0, 1 - 2 * MM / H, txt, fontsize=8, weight='bold', va='top')

# cluster legend under panel a: one text box per number
x0 = left / W; y0 = (bot - 5.5 * MM) / H; dx = (wa / 5) / W
entries = [(colour[r], str(p)) for r, p in sorted(REPRO_TO_PUB.items(), key=lambda kv: kv[1])] + \
          [(colour[r], '–') for r in sorted(EXTRA)]
for i, (col, lab) in enumerate(entries):
    xi = x0 + (i % 5) * dx; yi = y0 - (i // 5) * 3.6 * MM / H
    fig.add_artist(Line2D([xi], [yi], marker='o', ms=4, mfc=col, mec='none', ls='', transform=fig.transFigure))
    fig.text(xi + 1.6 * MM / W, yi, lab, fontsize=6, va='center')
# landmark legend under panel c
lx = axc.get_position().x0 + (wc / 2) / W; ly = (bot - 3.0 * MM) / H
for j, (mk, col, lab) in enumerate((('+', '#00b000', 'BMCR'), ('x', '#d000d0', 'Visium'))):
    xi = lx + j * (wc / 4) / W
    fig.add_artist(Line2D([xi], [ly], marker=mk, ms=4, mec=col, mew=1.0, ls='', transform=fig.transFigure))
    fig.text(xi + 1.6 * MM / W, ly, lab, fontsize=6, va='center')

# save; the font name in the SVG is rewritten to Arial
out = f'{va.FIG_A}/fig_main_registration_overview_3922_724_AuA1_{args.reg}'
fig.savefig(out + '.svg', dpi=300); fig.savefig(out + '.png', dpi=300)
s = open(out + '.svg').read(); s = re.sub(r"'?Liberation Sans'?", 'Arial', s); open(out + '.svg', 'w').write(s)
w_out = float(re.search(r'<svg[^>]*width="([\d.]+)pt"', s).group(1))
print(f'{out}.svg: width {w_out:.3f} pt (main figure {W_PT:.3f} pt), height {H * 25.4:.0f} mm, BMCR y = {Y}, '
      f'{len(k)} landmark pairs; text elements {s.count("<text")}, tspans {s.count("<tspan")}; '
      f'font sizes {sorted(set(re.findall(r"font-size: ([\d.]+)px", s)))}; strokes {sorted(set(re.findall(r"stroke-width: ([\d.]+)", s)))}')

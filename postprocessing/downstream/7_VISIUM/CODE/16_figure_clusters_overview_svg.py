"""Overview of the Visium clusters of patch 3922 on its H&E image, in the colours used for the rows of the main figure.

usage: python 16_figure_clusters_overview_svg.py
       visium_aua1_pipeline.ipynb runs it (Step 5).

Inputs: outputs/visium_3922_processed.h5ad (01_visium_clusters.py) and spatial/tissue_hires_image.png of the patch (H&E).

Clusters come from 01_visium_clusters.py (Leiden, fixed settings). The seven clusters shown in the main figure use
the published cluster numbers and the same colours as in its column 1 (tab10 by published number). The reproduced
clustering numbers one of them differently (reproduced 8 = published 9); the remaining reproduced clusters (not shown
in the main figure, and with no published number to map to) are drawn in light gray as "other".
Display as in 11_figure_visium_ish_svg.py: H&E lightened by vq_aua1.HE_FADE (10 %) towards white, vivid tab10 colours, spots drawn at 85 um (true 55 um).
Print specs: 85 mm wide (single column); Arial 6-8 pt as editable <text>; line widths 0.5-1.5 pt.
Outputs: figures/aua1/fig_supp_clusters_3922_724_AuA1.svg (+ .png preview)
"""
import re, warnings
warnings.filterwarnings('ignore')
import numpy as np, anndata as an
from PIL import Image
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D             # legend markers
import vq_common as v, vq_bmcr as vb, vq_aua1 as va

MM = 1 / 25.4
plt.rcParams.update({'svg.fonttype': 'none', 'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial'],
                     'font.size': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.5, 'legend.frameon': False})
REPRO_TO_PUB = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 6: 6, 8: 9}        # reproduced cluster -> published number (main figure)
MARKER = {0: 'prkcd', 1: 'cplx3', 2: 'etv1', 3: 'pvalb', 4: 'pde10a', 6: 'cryab', 9: 'nr4a2'}   # published -> gene
TAB = plt.get_cmap('tab10').colors
OTHER = '#c8c8c8'
HE_FADE, SPOT_UM = va.HE_FADE, 85.0

# ---------------- clusters, H&E image and spot positions (hires image pixels: x = column, y = row)
P = vb.Patch('3922_724_AuA1')
ad = an.read_h5ad(f'{v.OUT}/visium_3922_processed.h5ad'); ad = ad[ad.obs.in_tissue == 1]
sf = P.scalefactors(); hs = sf['tissue_hires_scalef']
he = np.asarray(Image.open(P.visium + 'spatial/tissue_hires_image.png').convert('RGB')).astype(float)
he = (he * (1 - HE_FADE) + 255 * HE_FADE).astype(np.uint8)
xy = ad.obs[['pxl_col', 'pxl_row']].to_numpy() * hs
cl = ad.obs['clusters'].astype(int).to_numpy()
pad = 40
xl = (xy[:, 0].min() - pad, xy[:, 0].max() + pad); yl = (xy[:, 1].max() + pad, xy[:, 1].min() - pad)

# ---------------- layout (inches) and spots: clusters without a published number first, then the seven named ones
W = 85 * MM; panel = 62 * MM
H = panel * (yl[0] - yl[1]) / (xl[1] - xl[0]) + 12 * MM          # + room for headers and the scale bar below
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([2 * MM / W, 6 * MM / H, panel / W, (H - 12 * MM) / H])
ax.imshow(he)
s_spot = (SPOT_UM / P.um_per_fullres() * hs * (panel * 72) / (xl[1] - xl[0])) ** 2   # marker area in pt^2
other = ~np.isin(cl, list(REPRO_TO_PUB))
ax.scatter(xy[other, 0], xy[other, 1], s=s_spot, color=OTHER, lw=0, rasterized=True)
for rep, pub in REPRO_TO_PUB.items():
    m = cl == rep
    ax.scatter(xy[m, 0], xy[m, 1], s=s_spot, color=va.cluster_colour(pub), lw=0, rasterized=True)
ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_xticks([]); ax.set_yticks([])
# 1 mm scale bar
um_px = P.um_per_fullres() / hs                                     # um per hires px (from the 100 um spot pitch)
yb = yl[0] + 0.035 * (yl[0] - yl[1])                                # just below the image (y axis is inverted)
ax.plot([xl[0], xl[0] + 1000 / um_px], [yb] * 2, 'k-', lw=1.5, solid_capstyle='butt', clip_on=False)
ax.text(xl[0] + 1000 / um_px + 15, yb, '1 mm', fontsize=6, va='center', clip_on=False)
# legend drawn by hand so that each number and each gene name is one editable text element (no per-letter spans)
x0 = (2 * MM + panel + 2.5 * MM) / W; y = 1 - 9 * MM / H; dy = 4.2 * MM / H
fig.text(x0 - 1 * MM / W, 1 - 3 * MM / H, 'Cluster', fontsize=7, weight='bold', va='top')
entries = [(va.cluster_colour(p), str(p), MARKER[p]) for p in sorted(REPRO_TO_PUB.values())] + [(OTHER, 'other', '')]
for col, num, gene in entries:
    fig.add_artist(Line2D([x0], [y], marker='o', ms=5, mfc=col, mec='none', ls='', transform=fig.transFigure))
    fig.text(x0 + 2.2 * MM / W, y, num, fontsize=7, va='center')
    if gene:
        fig.text(x0 + 5.0 * MM / W, y, gene, fontsize=7, va='center', style='italic')
    y -= dy
# save; the font name in the SVG is rewritten to Arial
out = f'{va.FIG_A}/fig_supp_clusters_3922_724_AuA1'
fig.savefig(out + '.svg', dpi=300); fig.savefig(out + '.png', dpi=300)
s = open(out + '.svg').read(); s = re.sub(r"'?Liberation Sans'?", 'Arial', s); open(out + '.svg', 'w').write(s)
print(out, f'{W / MM:.0f} x {H / MM:.0f} mm; clusters drawn:', {f'repro {r}': f'published {p}' for r, p in REPRO_TO_PUB.items()},
      '; other:', sorted(set(cl[other])), f'({other.sum()} spots)')

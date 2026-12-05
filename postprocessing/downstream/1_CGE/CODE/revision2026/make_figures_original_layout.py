"""Fig. 3 and the cortex-only / subcortex-only CGE figures in the LAYOUT OF THE EARLIER MANUSCRIPT, with the 2026 results.

Earlier versions (2025 revision, made by hand from notebook outputs; not reproducible from code):
    Fig. 3                    VIS/zold/FOR_REVISIONS_2025/figure_WHOLEBRAIN.{png,svg}
    cortex + HipF only        OUTPUTS/FOR_REVISIONS/rosa_revision_20250328/CORTEX_HIPPO_L.png   (288 parcels)
    subcortex only            OUTPUTS/FOR_REVISIONS/rosa_revision_20250328/SUBCORTEX_L.png      (288 parcels)
Each had a CGE heatmap with region brackets, CGE against distance with binned means and an exponential fit, and maps of
principal components (parcel centroids coloured by PC score, side view). Fig. 3 also had region masks with MATLAB 3D
renders of the parcels (panel b) and the λ scaling plot (panel d).

What is the same as before: panel content and order, jet colour maps, region brackets, PC maps seen from the side.
What changed (2026 analysis, as in the manuscript text):
  - data: anat_stpt300 (primary), anat_stpt_cortex300 and anat_stpt_subcortex300 (each region divided into parcels of
    about equal volume that do not cross region boundaries; full-voxel k-means, n_init = 5);
  - CGE: genes z-scored across parcels, Pearson correlation across genes, no PCA (was parcel z-score + PCA 95%);
  - CGE against distance: ALL pairs (negative CGE included; before: CGE > 0 only), 20 equal-count bins, fit
    A exp(-d/λ) + f0 to all pairs, λ with the marmoset x parcel bootstrap 95% CI (from each run's results.json);
  - PC maps: RECOMPUTED here, principal components of the same normalised parcel x gene matrix used for CGE (before: of
    the parcel-z-scored matrix); the sign of a PC is arbitrary. Rendered as in the earlier figures (rosa2 notebook cell
    121): matplotlib 3D scatter of the parcel centres in world coordinates, jet, depth shading, view_init(0, 0); the
    axes are zoomed and the end-on axis has no tick labels. One file per PC in original_layout/pc_maps_single/. The scores,
    loadings and variance explained are also written as csv (OUTPUTS/REVISION2026_v2_fullvox_ninit5/pc_maps/);
  - Fig. 3 panel b: the MATLAB 3D renders could not be remade (made by hand, no code). They are replaced by sagittal
    slices of the region masks and of the parcels. Panel b can be swapped back for the 3D renders by hand.

Print format (2026-11-17): figures are drawn at their final size (183 mm = 7.2 in wide, two journal columns), so font
sizes and line weights in the svg are the printed ones: all text 6–8 pt Arial, all lines 0.5–1.5 pt. Arial is not
installed on the server; Liberation Sans (identical letter widths) is used to lay out the text and the svg names the
font as Arial, so it shows in Arial wherever Arial is installed. Text stays editable text in the svg. check_svg() lists
every font size and stroke width in the written svg files and fails if one is outside these limits.

Fig. 3 is controlled from the notebook Fig3_original_layout.ipynb (options for PCs, panel b slice and resolution, page
height; region check of panel a; copies the result to VIS/FOR_MANUSCRIPT/alternatives/). Since 2026-11-18: panel b is
drawn from upsampled slices and the svg rasters are written at 600 dpi (they were 72 dpi); Fig. 3 shows PC1–5.

Run everything (about 1 min, reads only saved outputs):
    cd 1_CGE/CODE/revision2026 && ~/.venvs/shimogori-cge/bin/python make_figures_original_layout.py [--pcs 1,4]
Writes: VIS/REVISION2026_v2_fullvox_ninit5/original_layout/
            Fig3_original_layout.{png,svg}, Fig_cortex_only.{png,svg}, Fig_subcortex_only.{png,svg}, PCmaps_<atlas>.{png,svg}
        OUTPUTS/REVISION2026_v2_fullvox_ninit5/pc_maps/
            <atlas>_pc_scores.csv (per parcel: label, region, centroid in mm on the parcellation grid, PC1–5 scores),
            <atlas>_pc_loadings.csv (per gene: gene-list row, gene folder, PC1–5 loadings), pc_variance.csv
"""
import os
import re
import json
import glob
import argparse

import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt

import make_figures_v2 as mf
cg = mf.cg

OUT = mf.FIGDIR + '/original_layout'
PCOUT = mf.OUTV2 + '/pc_maps'
GENE_LIST = os.path.normpath(os.path.join(mf.HERE, '../../../../202402_done_genes.txt'))   # row order of the gene matrices
STPT_SEG = mf.SEGDIR + mf.SEGFILE['stpt']
CROP = (slice(0, 128), slice(93, 318), slice(None))           # parcellation grid = atlas[:128, 93:318, :] (left hemisphere)
CTX_IDS = [1, 17]                                              # STPT cortex_L, hippocampus_L
# region order in the heatmaps (as in the earlier figures): cortex + HipF, then the subcortex
ORDER = ['CER', 'HipF', 'THAL', 'Cd', 'Pu', 'Acb', 'SC/IC', 'PAG', 'AMG', 'ic', 'Cl', 'Pn', 'BNST', 'SN', 'GP', 'CB', 'SEP']
SHORT = dict(mf.SHORT, **{'Bed nucleus of the stria terminalis': 'BNST'})

# ---- print format: sizes in pt at the final size -----------------------------------------------------------------
WIDTH = 7.2                                                    # in (183 mm, two columns)
FS, FS_SMALL, FS_TITLE, FS_LETTER = 7, 6, 7, 8                 # pt: default text, region labels/ticks/legend, titles, panel letters
LW_MIN, LW_MAX, FS_MIN, FS_MAX = 0.5, 1.5, 6, 8
STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans'], 'font.size': FS,
         'axes.titlesize': FS_TITLE, 'axes.labelsize': FS, 'xtick.labelsize': FS_SMALL, 'ytick.labelsize': FS_SMALL,
         'legend.fontsize': FS_SMALL, 'figure.titlesize': FS_LETTER,
         'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.minor.width': .5,
         'ytick.minor.width': .5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5,
         'ytick.minor.size': 1.5, 'lines.linewidth': 1.0, 'lines.markeredgewidth': .5, 'patch.linewidth': .5,
         'legend.frameon': True, 'legend.framealpha': 1, 'legend.edgecolor': '0.6',
         'svg.fonttype': 'none',                               # keep text as text (editable, font named in the svg)
         'axes.unicode_minus': False}
LINE = dict(c='0.3', lw=.5, clip_on=False)                     # region brackets


# ---------------------------------------------------------------------------------------------------------------
# data of one parcellation
# ---------------------------------------------------------------------------------------------------------------
def load(atlas):
    """everything drawn for one parcellation, from its results.json, cache and parcellation file"""
    R = json.load(open(f'{mf.OUTV2}/{atlas}/results.json'))
    d = dict(np.load(f'{mf.OUTV2}/cache/{atlas}.npz', allow_pickle=True))
    C, _ = cg.cge_matrix(d['G'], d['vol'], **mf.PRIM)
    D = cg.centroid_distances(d['comw']); dd, cc, _ = cg.pairs(C, D)
    reg = pd.read_csv(f'{mf.OUTV2}/parcellations/{atlas}/parcel_regions.csv').set_index('label')['region_name'].str.split(' \\(').str[0]
    preg = np.array([SHORT.get(r, r) for r in reg.loc[d['labels']].values])
    order = np.argsort([ORDER.index(r) for r in preg], kind='stable')   # region by region, label order within a region
    # PCs of the normalised parcel x gene matrix used for CGE (genes z-scored, then each parcel z-scored, as cge_matrix)
    X = (d['G'] / d['vol'][None, :]).T.astype(float)
    X = (X - X.mean(0)) / X.std(0, ddof=1)
    X = (X - X.mean(1, keepdims=True)) / X.std(1, ddof=1, keepdims=True)
    S, Vk, _, ev = cg.pca_scores(X, k=5)
    # parcel centroids in voxels of the parcellation grid (same axes as the slices)
    parc = np.load(f'{mf.OUTV2}/parcellations/{atlas}/parcellation.npy')
    idx = np.nonzero(parc); lab = parc[idx]
    n = np.bincount(lab, minlength=parc.max() + 1).astype(float)
    cen = np.stack([np.bincount(lab, weights=i, minlength=parc.max() + 1) / np.maximum(n, 1) for i in idx], 1)[d['labels']]
    p = R['primary']; ci = R['uncertainty']['twoway']['lam']
    return dict(R=R, C=C, dd=dd, cc=cc, preg=preg, order=order, S=S, Vk=Vk, evr=ev[:5] / ev.sum(), cen=cen, parc=parc,
                labels=d['labels'], comw=d['comw'], keep_genes=d['keep_genes'], A=p['A'], lam=p['lam'], f0=p['f0'], lo=ci['lo'], hi=ci['hi'],
                n=len(d['labels']))


def save_pcs(P, atlas):
    """PC scores per parcel and loadings per gene as csv, so the PC maps can be redrawn or reused"""
    os.makedirs(PCOUT, exist_ok=True)
    sc = pd.DataFrame({'label': P['labels'], 'region': P['preg'],
                       'x_mm': P['cen'][:, 0] * .1, 'y_mm': P['cen'][:, 1] * .1, 'z_mm': P['cen'][:, 2] * .1})
    for k in range(5):
        sc[f'PC{k + 1}'] = P['S'][:, k]
    sc.to_csv(f'{PCOUT}/{atlas}_pc_scores.csv', index=False, float_format='%.6g')
    genes = [l.strip() for l in open(GENE_LIST) if l.strip()]
    rows = np.flatnonzero(P['keep_genes'])
    ld = pd.DataFrame({'gene_list_row': rows, 'gene_folder': ['/'.join(genes[r].split('/data/')[1].split('/')[::2]) for r in rows]})
    for k in range(5):
        ld[f'PC{k + 1}'] = P['Vk'][k]
    ld.to_csv(f'{PCOUT}/{atlas}_pc_loadings.csv', index=False, float_format='%.6g')
    return {'atlas': atlas, **{f'PC{k + 1}_variance_pct': 100 * P['evr'][k] for k in range(5)}}


# ---------------------------------------------------------------------------------------------------------------
# panels
# ---------------------------------------------------------------------------------------------------------------
def region_table(P, atlas, seg=None):
    """Panel a check: the region blocks along the x and y axes of the CGE matrix, in drawing order, with their parcel
    index range, and a check of each parcel's region against the atlas voxels.
      region_name   from OUTPUTS/.../parcellations/<atlas>/parcel_regions.csv (written by make_anat_parcellations.py
                    when the parcellation was made: each atlas region is split into parcels, so every parcel has one region)
      short         abbreviation drawn in the figure (SHORT, from make_figures_v2.py)
      atlas_check   share of the parcels' voxels whose STPT segmentation label equals the region id in parcel_regions.csv
                    (1.0 = every voxel of every parcel of this block lies in that region)"""
    reg = pd.read_csv(f'{mf.OUTV2}/parcellations/{atlas}/parcel_regions.csv').set_index('label')
    o = P['order']; lab = P['labels'][o]; names = P['preg'][o]
    seg = np.asarray(nib.load(STPT_SEG).dataobj)[CROP].astype(int) if seg is None else seg
    m = P['parc'] > 0; pv = P['parc'][m]; sv = seg[m]
    expected = reg['region'].reindex(np.arange(P['parc'].max() + 1)).fillna(-1).values.astype(int)
    rows = []
    for nm, s, e in _segments(names):
        ls = lab[s:e]; inblk = np.isin(pv, ls)
        rows.append(dict(short=nm, region_name=reg.loc[ls[0], 'region_name'], stpt_region_id=int(reg.loc[ls[0], 'region']),
                         n_parcels=e - s, matrix_rows=f'{s + 1}–{e}', labelled_in_figure=(e - s) >= 5,
                         atlas_check=float((sv[inblk] == expected[pv[inblk]]).mean())))
    return pd.DataFrame(rows)


def _segments(names):
    out, s = [], 0
    for i in range(1, len(names) + 1):
        if i == len(names) or names[i] != names[s]:
            out.append((names[s], s, i)); s = i
    return out


def heatmap(ax, P, groups=False, cbar=True, min_label=5, tick_step=None, label_groups=None):
    """CGE matrix, parcels ordered by region; region brackets on top and left, names joined to their brackets by leader
    lines (_region_labels). Regions with fewer than min_label parcels get a bracket but no name (min_label=1: name all)"""
    o = P['order']; C = P['C'][np.ix_(o, o)]; names = P['preg'][o]; n = len(names)
    im = ax.imshow(C, cmap='jet', vmin=-1, vmax=1, interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    if tick_step:                                                  # parcel numbers (matrix row/column, 1-based) on the bottom and right
        t = np.arange(0, n, tick_step)
        ax.set_xticks(t); ax.set_xticklabels([str(v + 1) for v in t], rotation=90 if n / tick_step > 8 else 0)   # vertical when dense
        ax.set_yticks(t); ax.set_yticklabels([str(v + 1) for v in t])
        ax.tick_params(top=False, labeltop=False, bottom=True, labelbottom=True, left=False, labelleft=False,
                       right=True, labelright=True, pad=1)
        ax.set_xlabel('brain parcel', labelpad=1)
    segs = _segments(names)
    off = 0.025 * n
    for nm, s, e in segs:                                          # brackets cover the region's rows exactly, with a small gap between regions
        a, b = s - .5 + .15, e - .5 - .15
        ax.plot([a, a, b, b], [-off * .5, -off, -off, -off * .5], **LINE)
        ax.plot([-off * .5, -off, -off, -off * .5], [a, a, b, b], **LINE)
    # label_groups: {'Cl/Pn/SN/GP': ['Cl', 'Pn', 'SN', 'GP']} = one name (and leader) for adjacent small regions, as the
    # submitted figure did; each region keeps its own bracket
    member = {r: g for g, rs in (label_groups or {}).items() for r in rs}
    pending_labels, done = [], set()
    for nm, s, e in segs:
        g = member.get(nm)
        if g is None:
            if e - s >= min_label:
                pending_labels.append((nm, (s + e - 1) / 2))
        elif g not in done:
            span = [(s2, e2) for nm2, s2, e2 in segs if member.get(nm2) == g]
            pending_labels.append((g, (min(a for a, _ in span) + max(b for _, b in span) - 1) / 2)); done.add(g)
    if groups:                                                     # outer brackets: cortex + HipF | subcortex
        # b = number of cortex + HipF parcels; the two groups are drawn with a gap and end caps so the split is visible
        b = int(np.isin(names, ['CER', 'HipF']).sum()); off = 0.25 * n; gap = 0.006 * n; cap = 0.02 * n
        for (s, e, nm) in [(0, b, 'cerebral cortex + HipF'), (b, n, 'subcortex')]:
            s0, e0 = s - .5 + gap, e - .5 - gap
            ax.plot([s0, s0, e0, e0], [-off + cap, -off, -off, -off + cap], c='k', lw=.8, clip_on=False)
            ax.text((s + e - 1) / 2, -off * 1.05, nm, ha='center', va='bottom', fontsize=FS, clip_on=False)
            ax.plot([-off + cap, -off, -off, -off + cap], [s0, s0, e0, e0], c='k', lw=.8, clip_on=False)
            ax.text(-off * 1.05, (s + e - 1) / 2, nm, ha='right', va='center', rotation=90, fontsize=FS, clip_on=False)
    ax.set_xlim(-.5, n - .5); ax.set_ylim(n - .5, -.5)
    if not cbar:
        _region_labels(ax, pending_labels, n, off); return
    if cbar:
        cb = plt.colorbar(im, ax=ax, fraction=.046, pad=.1 if tick_step else .03); cb.set_label('CGE', fontsize=FS)
    _region_labels(ax, pending_labels, n, off)


def _spread(pos, gap, lo, hi):
    """move sorted positions apart to at least `gap`, staying within [lo, hi] and as close to their targets as possible"""
    p = np.array(pos, float)
    for i in range(1, len(p)):
        p[i] = max(p[i], p[i - 1] + gap)
    if len(p) and p[-1] > hi:
        p[-1] = hi
        for i in range(len(p) - 2, -1, -1):
            p[i] = min(p[i], p[i + 1] - gap)
    if len(p) and p[0] < lo:
        p += lo - p[0]
    return p


def _region_labels(ax, labels, n, off):
    """region names on top (vertical) and left of the matrix, each joined to the middle of its bracket by a thin leader
    line (as the submitted figure); names are spread apart so they never overlap, however small the region"""
    if not labels:
        return
    ax.apply_aspect()
    w_in = ax.get_position().width * ax.figure.get_size_inches()[0]
    gap = (FS_SMALL * 1.1 / 72) / w_in * n                       # one line of 6-pt text, in matrix rows
    names = [l[0] for l in labels]; c = np.array([l[1] for l in labels])
    p = _spread(c, gap, -.5 + gap / 2, n - .5 - gap / 2)
    y1, y2 = off * 1.6, off * 3.2                                # leader: straight out of the bracket, then slanted to the name
    for nm, ci, pi in zip(names, c, p):
        ax.plot([ci, ci, pi], [-off, -y1, -y2], c='0.5', lw=.5, clip_on=False)
        ax.text(pi, -y2 - off * .2, nm, ha='center', va='bottom', rotation=90, fontsize=FS_SMALL, clip_on=False)
        ax.plot([-off, -y1, -y2], [ci, ci, pi], c='0.5', lw=.5, clip_on=False)
        ax.text(-y2 - off * .2, pi, nm, ha='right', va='center', fontsize=FS_SMALL, clip_on=False)


def scatter(ax, P, title=None, zero_line=True, dot_size=.5, dot_alpha=.25):
    """CGE against distance: all pairs, 20 equal-count bin means, exponential fit to all pairs (λ and 95% CI)"""
    xs, ys, _, _ = cg.binned(P['dd'], P['cc'], 20); xx = np.linspace(P['dd'].min(), P['dd'].max(), 300)
    ax.scatter(P['dd'], P['cc'], s=dot_size, c='tab:blue', alpha=dot_alpha, edgecolors='none', rasterized=True)   # s = marker area in pt²
    ax.plot(xs, ys, 'o', c='k', ms=2.5); ax.plot(xx, P['A'] * np.exp(-xx / P['lam']) + P['f0'], '--', c='r', lw=1)
    if zero_line:
        ax.axhline(0, c='k', lw=.5)
    ax.set_xlabel('distance between brain parcels (mm)'); ax.set_ylabel('correlated gene expression')
    ax.text(.97, .95, f"λ = {P['lam']:.2f} mm\n95% CI {P['lo']:.2f}–{P['hi']:.2f} mm", transform=ax.transAxes, ha='right', va='top', color='r', fontsize=FS)
    if title:
        ax.set_title(title)


def pcmap(ax, P, k, cbar=True, s=10, cbar_shrink=1.0, zlabels=True, cbar_loc='right', title=None):
    """PC map rendered as in the earlier figures (rosa2 notebook, cell 121, "from henrik"): matplotlib 3D scatter of the
    parcel centres of mass in world coordinates (COM_world = affine[:3, :3] @ COM, here the cached `comw`), coloured by
    the PC score with 'jet' (colour range = min..max of the scores, as before), default depth shading, seen with
    view_init(0, 0), colorbar(fraction=0.02, pad=0). `ax` must be a 3D axes (projection='3d').
    Only the marker size is set (s), because the panels are smaller than the notebook's default figure."""
    c = P['comw']
    sc = ax.scatter(c[:, 0], c[:, 1], c[:, 2], c=P['S'][:, k], cmap='jet', s=s)
    ax.view_init(0, 0)
    # two changes from the notebook: zoom (matplotlib pads 3D axes heavily, so the points filled only half the panel)
    # and no tick labels on the x axis, which is seen end-on (in the notebook they were squeezed into one corner)
    ax.set_box_aspect(None, zoom=1.45)
    ax.set_xticks([])
    title = f"PC{k + 1} ({100 * P['evr'][k]:.1f}% of variance)" if title is None else title
    ax.tick_params(pad=0)
    if cbar and cbar_loc == 'top':                                # as the submitted figure: horizontal colourbar above the map
        cb = plt.colorbar(sc, ax=ax, location='top', fraction=.06, pad=-.02, shrink=cbar_shrink, aspect=14)
        cb.ax.tick_params(pad=1, length=2)
        cb.ax.set_title(title, loc='left', pad=3)
    else:
        ax.set_title(title, loc='left', y=.93)
        if cbar:
            cb = plt.colorbar(sc, ax=ax, fraction=.02, pad=0, shrink=cbar_shrink)
            cb.ax.tick_params(pad=1)
    if not zlabels:                                                # small multiples: vertical tick labels on the first map only
        ax.set_zticklabels([])


def _slice_x(seg):
    """sagittal slice (index on axis 0) that shows the most annotated regions (ties: the most subcortical voxels)"""
    nreg = np.array([len(np.unique(seg[x])) for x in range(seg.shape[0])])
    nsub = ((seg > 0) & ~np.isin(seg, CTX_IDS)).sum((1, 2))
    return int(np.lexsort((nsub, nreg))[-1])


def masks_and_parcels(axs, P, seg, x, upsample=8):
    """Fig. 3 b (replaces the MATLAB 3D renders): for cortex + HipF and for the subcortex, the region mask and the parcels
    of the primary parcellation on one sagittal slice. The slice is enlarged `upsample` times (each voxel -> upsample x
    upsample pixels, no smoothing) so that region outlines are thin; the image is then drawn at the save dpi (600)."""
    up = lambda a: np.repeat(np.repeat(a, upsample, 0), upsample, 1)
    sl = up(seg[x].T); pl = up(P['parc'][x].T)
    rng = np.random.default_rng(0); lut = np.r_[0, rng.permutation(P['parc'].max()) + 1]
    cmap_p = plt.get_cmap('twilight').copy(); cmap_p.set_under('white')
    ctx_lab = set(P['labels'][np.isin(P['preg'], ['CER', 'HipF'])].tolist())
    ctx_vox = np.isin(pl, list(ctx_lab)); sub_vox = (pl > 0) & ~ctx_vox
    outline = mf.outline(sl)
    if upsample >= 4:                                              # outlines 2 sub-pixels wide (0.2 voxel at upsample 10)
        outline |= np.roll(outline, 1, 0) | np.roll(outline, 1, 1)
    ext = (0, sl.shape[1] / upsample, 0, sl.shape[0] / upsample)   # axes in voxels of the original grid
    for row, (nm, regmask, parcmask) in enumerate([('cortex + HipF', np.isin(sl, CTX_IDS), ctx_vox),
                                                   ('subcortex', (sl > 0) & ~np.isin(sl, CTX_IDS), sub_vox)]):
        a1, a2 = axs[row]
        rgb = np.ones(sl.shape + (3,))
        rgb[sl > 0] = .85
        if row == 0:
            rgb[sl == 1] = (.5, 1, .5); rgb[sl == 17] = (.6, 0, 0)
        else:
            u = np.unique(sl[regmask]); cm = plt.get_cmap('jet', len(u) + 1)
            for i, r in enumerate(u):
                rgb[sl == r] = cm(i + 1)[:3]
        rgb[outline] = .35                                         # region outlines are image pixels, not lines
        a1.imshow(rgb, origin='lower', interpolation='nearest', extent=ext); a1.set_title(f'{nm}: brain regions', loc='left', fontsize=FS_SMALL)
        img = np.where(parcmask, lut[pl], -1).astype(float)
        a2.imshow(np.ones(sl.shape), cmap='gray', vmin=0, vmax=1, origin='lower', extent=ext)
        a2.imshow(np.ma.masked_less(img, 0), cmap=cmap_p, origin='lower', interpolation='nearest', extent=ext)
        a2.contour(sl > 0, levels=[.5], colors='0.4', linewidths=.5, origin='lower', extent=ext)
        a2.set_title(f'brain parcels ({len(ctx_lab) if row == 0 else P["n"] - len(ctx_lab)})', loc='left', fontsize=FS_SMALL)
        for a in (a1, a2):
            a.axis('off')


# colours of the submitted figure (figure_WHOLEBRAIN2.svg): mouse ages = matplotlib "Dark2", marmoset purple, human grey
AGE_COL = {'E11pt5': '#1b9e77', 'E13pt5': '#d95f02', 'E15pt5': '#7570b3', 'E18pt5': '#e7298a', 'P4': '#66a61e',
           'P14': '#e6ab02', 'P28': '#a6761d'}
# label offsets (points) for each age, roughly where the submitted figure put them
AGE_OFF = {'E11pt5': (-4, 9, 'center'), 'E13pt5': (0, -9, 'center'), 'E15pt5': (2, -9, 'left'), 'E18pt5': (-2, 6, 'right'),
           'P4': (-3, 5, 'right'), 'P14': (-3, 7, 'right'), 'P28': (3, -8, 'left')}
COL_MARMOSET, COL_HUMAN, COL_POWER, COL_PROP = '#800080', '#808080', '#1e90ff', '#bcbd22'
# (2026-11-29) False = omit the open diamond (marmoset value with the Lau et al. normalisation and binning) from the λ panel;
# that value is still reported in STAR Methods and the Supplement.
SHOW_LAU_EXACT = True


def scaling_coloured(ax, P):
    """λ against brain size, coloured as in the submitted figure: each mouse age its own colour with its name, group
    names (mouse embryonic / postnatal, marmoset, human) in their colours, legend for the two scaling lines only.
    The animal drawings of the submitted figure are not drawn (paste them in by hand)."""
    R = P['R']; sc = R['scaling']; mouse = pd.DataFrame(sc['mouse']); human = sc['human']; lau = R['lau_exact']
    lam, lo, hi = P['lam'], P['lo'], P['hi']; dm = sc['marmoset_primary']['d']
    eb = dict(elinewidth=.8, capsize=1.5, capthick=.6)
    xg = np.geomspace(3, 200, 200)
    ax.plot(xg, 0.0735 * xg ** 1.22, c=COL_POWER, lw=1, label='power-law scaling')
    ax.plot(xg, 0.13 * xg, '--', c=COL_PROP, lw=1, label='proportional linear')
    for r in mouse.itertuples():
        c = AGE_COL.get(r.name, '0.3')
        ax.errorbar([r.d], [r.lam], yerr=[[r.lam - r.lo], [r.hi - r.lam]], fmt='o', c=c, ms=3, **eb)
        dx, dy, ha = AGE_OFF.get(r.name, (3, 3, 'left'))
        ax.annotate(r.name.replace('pt', '.'), (r.d, r.lam), xytext=(dx, dy), textcoords='offset points', ha=ha,
                    va='center', color=c, fontsize=FS_SMALL)
    ax.errorbar([human['d']], [human['lam']], yerr=[[human['lam'] - human['lo']], [human['hi'] - human['lam']]], fmt='o', c=COL_HUMAN, ms=3.5, **eb)
    ax.errorbar([dm], [lam], yerr=[[lam - lo], [hi - lam]], fmt='o', c=COL_MARMOSET, ms=3.5, **eb)
    if SHOW_LAU_EXACT:
        ax.errorbar([dm * 1.08], [lau['lam']], yerr=[[lau['lam'] - lau['lo']], [lau['hi'] - lau['lam']]], fmt='D', mfc='white',
                    c=COL_MARMOSET, ms=3, label='marmoset, Lau et al. pipeline', **eb)
    t = dict(fontsize=FS, ha='center', va='center')
    ax.annotate('marmoset', (dm, hi), xytext=(-14, 12), textcoords='offset points', color=COL_MARMOSET, **t)
    ax.annotate('human', (human['d'], human['lam']), xytext=(-8, 0), textcoords='offset points', color=COL_HUMAN, fontsize=FS, ha='right', va='center')
    e = mouse[mouse.name.str.startswith('E')]; pn = mouse[mouse.name.str.startswith('P')]
    ax.annotate('mouse\n(embryonic)', (e.d.iloc[1], e.hi.max()), xytext=(-6, 22), textcoords='offset points', color=AGE_COL['E11pt5'], **t)
    ax.annotate('mouse\n(postnatal)', (pn.d.iloc[-1], pn.lam.iloc[-1]), xytext=(14, -26), textcoords='offset points', color=AGE_COL['P28'], **t)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('maximum brain size, d (mm)'); ax.set_ylabel('spatial correlation length, λ (mm)')
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}')
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(fmt); axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    leg = ax.legend(loc='upper left', handlelength=1.8, edgecolor='k', fancybox=False)
    for txt, h in zip(leg.get_texts(), leg.legend_handles):
        c = h.get_color() if hasattr(h, 'get_color') else COL_MARMOSET
        txt.set_color(c if isinstance(c, str) else COL_MARMOSET)


def scaling(ax, P):
    """λ against brain size (same data as Fig. 3 panel b of make_figures_v2)"""
    R = P['R']; sc = R['scaling']; mouse = pd.DataFrame(sc['mouse']); human = sc['human']; lau = R['lau_exact']
    lam, lo, hi = P['lam'], P['lo'], P['hi']
    eb = dict(elinewidth=.8, capsize=0)
    ax.errorbar(mouse.d, mouse.lam, yerr=[mouse.lam - mouse.lo, mouse.hi - mouse.lam], fmt='o', c='0.3', ms=3, label='mouse (Lau et al. 2021)', **eb)
    ax.errorbar([human['d']], [human['lam']], yerr=[[human['lam'] - human['lo']], [human['hi'] - human['lam']]], fmt='s', c='0.3', ms=3.5, label='human cortex', **eb)
    ax.errorbar([sc['marmoset_primary']['d']], [lam], yerr=[[lam - lo], [hi - lam]], fmt='o', c='purple', ms=5, label='marmoset (this study)', **eb)
    if SHOW_LAU_EXACT:
        ax.errorbar([sc['marmoset_primary']['d'] * 1.06], [lau['lam']], yerr=[[lau['lam'] - lau['lo']], [lau['hi'] - lau['lam']]], fmt='D', mfc='none', c='purple', ms=3.5,
                    label='marmoset, Lau et al. pipeline', **eb)
    xg = np.geomspace(3, 200, 200)
    # unicode superscripts instead of mathtext: mathtext shrinks superscripts below 6 pt
    ax.plot(xg, 0.0735 * xg ** 1.22, c='tab:blue', lw=1, label='power law, λ = 0.0735 d¹·²²'); ax.plot(xg, 0.13 * xg, ':', c='goldenrod', lw=1, label='proportional, λ = 0.13 d')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('maximum brain size, d (mm)'); ax.set_ylabel('spatial correlation length, λ (mm)')
    # plain tick labels (1, 10, 100): the default 10^n labels use mathtext, whose exponents are drawn at 4.2 pt
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}')
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(fmt); axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(loc='upper left')


# ---------------------------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------------------------
def _letters(fig, cells, dx=.055, dy=.012):
    for i, (lab, cell) in enumerate(zip('abcdefghijklmn', cells)):
        bb = cell.get_position(fig)
        fig.text(bb.x0 - (dx[i] if isinstance(dx, (list, tuple)) else dx), bb.y1 + (dy[i] if isinstance(dy, (list, tuple)) else dy),
                 lab, fontsize=FS_LETTER, weight='bold')


def fig3_original_layout(P, pcs=(0, 1, 2, 3, 4), pcs_per_row=5, height=9.6, pc_row_height=.55, upsample=8, x=None,
                         pc_marker=None, pc_letter='per_map'):
    """a heatmap | b region masks + parcels; c CGE vs distance | d scaling; then the PC maps (0-based indices `pcs`),
    `pcs_per_row` per row. The earlier figure showed PCA1 and PCA4 as e, f: pcs=(0, 3), pcs_per_row=2.
    height: figure height (in); pc_row_height: height of one PC row relative to the heatmap row (1.15);
    upsample: panel b enlargement; x: sagittal slice of panel b (None = the slice with most regions, _slice_x);
    pc_letter: 'per_map' (e, f, g, ...) or 'one' (one letter for all PC maps)."""
    seg = np.asarray(nib.load(STPT_SEG).dataobj)[CROP].astype(int)
    x = _slice_x(seg) if x is None else x
    nrow = -(-len(pcs) // pcs_per_row)
    fig = plt.figure(figsize=(WIDTH, height))
    gs = fig.add_gridspec(2 + nrow, 1, height_ratios=[1.15, 1] + [pc_row_height] * nrow, hspace=.3, left=.12, right=.95, top=.92, bottom=.02)
    top = gs[0].subgridspec(1, 2, wspace=.38); mid = gs[1].subgridspec(1, 2, wspace=.38)
    heatmap(fig.add_subplot(top[0, 0]), P, groups=True)
    gb = top[0, 1].subgridspec(2, 2, wspace=.05, hspace=.2)
    masks_and_parcels([[fig.add_subplot(gb[r, c]) for c in range(2)] for r in range(2)], P, seg, x, upsample=upsample)
    scatter(fig.add_subplot(mid[0, 0]), P, zero_line=False); scaling(fig.add_subplot(mid[0, 1]), P)
    s = pc_marker or {1: 9, 2: 9, 3: 6, 4: 4, 5: 3}.get(pcs_per_row, 3)
    cells = []
    for r in range(nrow):
        row = gs[2 + r].subgridspec(1, pcs_per_row, wspace=.1 if pcs_per_row < 4 else .3)
        for c in range(pcs_per_row):
            i = r * pcs_per_row + c
            if i < len(pcs):
                small = pcs_per_row >= 4
                pcmap(fig.add_subplot(row[0, c], projection='3d'), P, pcs[i], s=s, cbar_shrink=.7 if small else 1,
                      zlabels=(c == 0) or not small); cells.append(row[0, c])
    let = [top[0, 0], top[0, 1], mid[0, 0], mid[0, 1]] + (cells if pc_letter == 'per_map' else cells[:1])
    _letters(fig, let, dx=[.13, .04, .09, .08] + [.01] * (len(let) - 4), dy=[.09, .09, .015, .015] + [.0] * (len(let) - 4))
    return fig


def fig3_submitted_layout(P, pcs=(0, 1, 2, 3, 4), width=WIDTH, height=None, row_ratios=(.36, .40, .22), upsample=8, x=None,
                          pc_marker=3, coloured_scaling=True, dot_size=1.5, dot_alpha=.4, heatmap_ticks=50, min_label=1,
                          label_groups=None):
    """Fig. 3 in the arrangement and proportions of the SUBMITTED figure (figure_WHOLEBRAIN2.svg, 206.6 x 220.3 mm):
        a CGE vs distance        | b λ vs brain size (coloured as submitted)
        c region masks + parcels | d CGE matrix
        e PC maps in one row, horizontal colourbars on top
    row_ratios: heights of the three rows measured in the submitted figure (0.36 / 0.40 / 0.24 of the height);
    height None = the submitted aspect ratio (220.3 / 206.6) at `width`."""
    seg = np.asarray(nib.load(STPT_SEG).dataobj)[CROP].astype(int)
    x = _slice_x(seg) if x is None else x
    height = width * 220.30 / 206.65 if height is None else height
    fig = plt.figure(figsize=(width, height))
    gs = fig.add_gridspec(3, 1, height_ratios=row_ratios, hspace=.58, left=.09, right=.94, top=.97, bottom=.01)
    r1 = gs[0].subgridspec(1, 2, wspace=.3); r2 = gs[1].subgridspec(1, 2, wspace=.42, width_ratios=[1, 1])
    scatter(fig.add_subplot(r1[0, 0]), P, zero_line=False, dot_size=dot_size, dot_alpha=dot_alpha)
    (scaling_coloured if coloured_scaling else scaling)(fig.add_subplot(r1[0, 1]), P)
    gb = r2[0, 0].subgridspec(2, 2, wspace=.05, hspace=.25)
    masks_and_parcels([[fig.add_subplot(gb[r, c]) for c in range(2)] for r in range(2)], P, seg, x, upsample=upsample)
    hm = r2[0, 1].subgridspec(1, 1)
    heatmap(fig.add_subplot(hm[0, 0]), P, groups=False, tick_step=heatmap_ticks, min_label=min_label, label_groups=label_groups)
    r3 = gs[2].subgridspec(1, len(pcs), wspace=.25)
    for i, k in enumerate(pcs):
        pcmap(fig.add_subplot(r3[0, i], projection='3d'), P, k, s=pc_marker, cbar_loc='top', cbar_shrink=.85,
              zlabels=(i == 0), title=f"PC{k + 1} ({100 * P['evr'][k]:.1f}%)")
    _letters(fig, [r1[0, 0], r1[0, 1], r2[0, 0], r2[0, 1], r3[0, 0]], dx=[.07, .07, .02, .08, .02], dy=[.01, .01, .0, .03, .02])
    return fig


def save(fig, folder, name, dpi=600):
    """png and svg; the svg's raster parts (panel b images, scatter points) are also written at `dpi`
    (matplotlib's svg default is 72 dpi, which made panel b blurry)"""
    fig.savefig(f'{folder}/{name}.png', dpi=dpi); fig.savefig(f'{folder}/{name}.svg', dpi=dpi)


def fig_subset(P, title):
    """cortex-only / subcortex-only figure: heatmap | CGE vs distance; PC1–5 maps"""
    fig = plt.figure(figsize=(WIDTH, 7.6))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.35, .8, .8], hspace=.4, wspace=.42, left=.08, right=.93, top=.88, bottom=.05)
    top = gs[0, :].subgridspec(1, 2, width_ratios=[1.45, 1], wspace=.45)
    heatmap(fig.add_subplot(top[0, 0]), P)
    scatter(fig.add_subplot(top[0, 1]), P, title='CGE against distance')
    for k in range(5):
        pcmap(fig.add_subplot(gs[1 + k // 3, k % 3], projection='3d'), P, k, s=4)
    fig.text(.02, .975, title, ha='left', va='top', fontsize=FS_LETTER, weight='bold')
    return fig


def fig_pcs(P, atlas):
    fig = plt.figure(figsize=(WIDTH, 4.2))
    for k in range(5):
        pcmap(fig.add_subplot(2, 3, k + 1, projection='3d'), P, k, s=6)
    fig.suptitle(f'{atlas}: principal components of the normalised parcel × gene matrix', fontsize=FS_LETTER)
    fig.subplots_adjust(left=.02, right=.95, top=.9, bottom=.03, wspace=.15, hspace=.15); return fig


def fig_pc_single(P, k):
    """one PC map per file, as the notebook saved them (stpt_<n>_WHOLEBRAIN_<k>.svg), for assembling figures by hand"""
    fig = plt.figure(figsize=(2.4, 2.1))
    pcmap(fig.add_subplot(projection='3d'), P, k, s=8)
    fig.subplots_adjust(left=0, right=.95, top=.92, bottom=.02); return fig


# ---------------------------------------------------------------------------------------------------------------
# svg: font name and check of font sizes / line weights
# ---------------------------------------------------------------------------------------------------------------
def fix_svg_font(path):
    """name the font Arial in the svg (text was laid out with Liberation Sans, which has Arial's letter widths)"""
    s = open(path).read()
    s = s.replace("'Liberation Sans'", 'Arial').replace('"Liberation Sans"', 'Arial').replace('Liberation Sans', 'Arial')
    open(path, 'w').write(s)


def check_svg(path):
    """every font size and every stroke width drawn in the svg (svg user unit = pt in matplotlib's output)"""
    s = open(path).read()
    fonts = sorted({float(v) for v in re.findall(r'font(?:-size)?:\s*(?:[a-z]+\s+)*([\d.]+)px', s)})
    fams = sorted(set(re.findall(r'font-family:\s*([^;"]+)', s)))
    strokes = []
    for st in re.findall(r'style="([^"]*)"', s):
        if 'stroke:' in st and 'stroke: none' not in st:
            w = re.search(r'stroke-width:\s*([\d.]+)', st)
            strokes.append(float(w.group(1)) if w else 1.0)    # svg default stroke width is 1
    strokes = sorted(set(round(w, 3) for w in strokes))
    bad = [f for f in fonts if not FS_MIN <= f <= FS_MAX] + [w for w in strokes if not LW_MIN <= w <= LW_MAX]
    return dict(file=os.path.basename(path), font_sizes_pt=fonts, font_families=fams, stroke_widths_pt=strokes, ok=not bad)


def main(pcs=(0, 1, 2, 3, 4)):
    matplotlib.use('Agg')
    plt.rcParams.update(STYLE)
    os.makedirs(OUT, exist_ok=True)
    var = []
    for atlas, name, title in [('anat_stpt300', 'Fig3_original_layout', None),
                               ('anat_stpt_cortex300', 'Fig_cortex_only', 'cerebral cortex and hippocampal formation only, {n} brain parcels'),
                               ('anat_stpt_subcortex300', 'Fig_subcortex_only', 'subcortex only, {n} brain parcels')]:
        P = load(atlas)
        var.append(save_pcs(P, atlas))
        fig = fig3_original_layout(P, pcs) if title is None else fig_subset(P, title.format(n=P['n']))
        save(fig, OUT, name); plt.close(fig)
        f2 = fig_pcs(P, atlas); save(f2, OUT, f'PCmaps_{atlas}'); plt.close(f2)
        os.makedirs(f'{OUT}/pc_maps_single', exist_ok=True)
        for k in range(5):
            f3 = fig_pc_single(P, k); save(f3, f'{OUT}/pc_maps_single', f'{atlas}_PC{k + 1}'); plt.close(f3)
        print(f"{atlas}: {P['n']} parcels, λ = {P['lam']:.3f} mm [{P['lo']:.3f}–{P['hi']:.3f}], PC1–5 variance "
              + ', '.join(f'{100 * v:.1f}%' for v in P['evr']) + f' -> {OUT}/{name}.png')
    pd.DataFrame(var).to_csv(f'{PCOUT}/pc_variance.csv', index=False, float_format='%.3f')
    ok = True
    for f in sorted(glob.glob(f'{OUT}/*.svg') + glob.glob(f'{OUT}/pc_maps_single/*.svg')):
        fix_svg_font(f); r = check_svg(f); ok &= r['ok']
        print(f"{r['file']:36s} fonts {r['font_families']} sizes {r['font_sizes_pt']} pt | line widths {r['stroke_widths_pt']} pt | {'OK' if r['ok'] else 'OUT OF RANGE'}")
    print('PC scores / loadings ->', PCOUT)
    if not ok:
        raise SystemExit('some svg font sizes or line widths are outside 6–8 pt / 0.5–1.5 pt')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pcs', default='1,2,3,4,5', help='PCs shown in Fig. 3 (1-based; earlier figure: 1,4). Layout options: use the notebook Fig3_original_layout.ipynb')
    a = ap.parse_args()
    main(tuple(int(x) - 1 for x in a.pcs.split(',')))

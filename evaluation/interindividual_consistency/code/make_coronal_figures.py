#!/usr/bin/env python
"""
Coronal-section figures: marmoset A map, marmoset B map and their overlay, side by side, at three coronal
levels per gene pair. Writes only to figures/coronal_sections/.

CALCR is excluded. Maps with a curated QC flag (map_qc_notes.tsv, path in QC_TSV; qc_status 'caution') get the
issue written after their map id (e.g. "472-8; tissue-processing artefacts"). In the combined figures the
anterior section is on the left and the pairs with a flagged map are the bottom rows. Gene names are lower-case
italic; all text is Liberation Sans (metric-compatible with Arial), 6–8 pt, kept as editable text in PDF
(TrueType, pdf.fonttype 42) and SVG (svg.fonttype none).

  figures/coronal_sections/S_coronal.(pdf|svg|png)                the pairs without a flagged map, then cdh2
  figures/coronal_sections/S_coronal_incl_cdh8_iapp.(pdf|svg|png) the same plus the cdh8 and iapp pairs
  figures/coronal_sections/pairs/<gene>.(pdf|svg|png)             one pair: rows = sections (anterior on
                                                                  top), columns = marmoset A | B | overlay
  figures/coronal_sections/coronal_slices_used.csv                the coronal slices shown for each pair

All panels show the maps binarised at p >= 0.5 (same as the overlay and the Dice), so the overlay is
exactly the union of the two single-animal panels: magenta = marmoset A, green = marmoset B, white = both.
Coronal levels per pair: the 20th, 50th and 80th percentile along the A/P axis of the voxels expressing in
either map. Array axis 1: low = posterior, so higher slice numbers / positive mm are more anterior.
mm are relative to the centre of the volume, not bregma.

Reads outputs/duplicate_gene_pairs.csv and maps_used.csv (duplicate_gene_consistency.py), outputs/lr_all_maps.csv
(lr_quality_filter.py), the bmcr_map of both maps of every pair, the brain mask and atlas (through make_figures.py)
and the QC table QC_TSV.

Run:  ~/projects_mnt/.venv/bin/python make_coronal_figures.py     (no arguments)
"""
import os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import duplicate_gene_consistency as base  # noqa: E402
import make_figures as mf                  # noqa: E402  (reuses Domain, colours, overlay, region outlines)

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'Nimbus Sans'],
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})

OUT = base.OUT_DEFAULT
FIG = os.path.join(os.path.dirname(OUT), 'figures', 'coronal_sections')
LR_MIN = 0.3             # lr_pass in coronal_slices_used.csv: both maps of the pair have an L/R Dice >= LR_MIN
EXCLUDE = {'CALCR'}      # gene pairs that are not shown
BOTTOM = ['CDH2', 'CDH8', 'IAPP']      # pairs with a flagged map, shown below the clean pairs in this order
QC_TSV = '/home/username/projects_mnt/shimogori_adult/revision2026/map_qc/map_qc_notes.tsv'
ISSUE_TEXT = {'low_staining': 'low staining', 'tissue_processing_artifact': 'tissue-processing artefacts',
              'pattern_discordant': 'atypical staining pattern'}
# map folder name -> issue text, for the maps with qc_status 'caution'
_qc = pd.read_csv(QC_TSV, sep='\t')
QC_LABEL = {r.record: ', '.join(ISSUE_TEXT.get(i.strip(), i.strip()) for i in r.qc_issues.split(';'))
            for r in _qc.itertuples() if r.qc_status == 'caution'}
QUANTILES = (0.2, 0.5, 0.8)             # A/P quantiles of the expressing voxels at which the coronal slices are taken
FS_SMALL, FS_MID, FS_BIG = 6, 7, 8      # font sizes (pt)
COL_A, COL_B = mf.MAG * 0.8, mf.GRN * 0.75   # colours of the text that names marmoset A and marmoset B
EXTS = ('pdf', 'svg', 'png')


def coronal_levels(a3, b3):
    """20/50/80th A/P percentile of expressing voxels, returned anterior first (descending slice index)"""
    prof = (a3 | b3).sum((0, 2)).astype(float)
    cdf = np.cumsum(prof) / prof.sum()
    return sorted((int(np.searchsorted(cdf, q)) for q in QUANTILES), reverse=True)


def panel(a2, b2, dom2, edge2, which):
    """RGB image of one slice: only map A (which = 'A'), only map B ('B') or both (any other value)."""
    z = np.zeros_like(a2)
    if which == 'A':
        return mf.overlay(a2, z, dom2, edge2)
    if which == 'B':
        return mf.overlay(z, b2, dom2, edge2)
    return mf.overlay(a2, b2, dom2, edge2)


def draw(ax, img, lr=False):
    """Show a panel without ticks and frame; lr=True writes L and R in the lower corners."""
    ax.imshow(img, origin='lower', interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    if lr:
        ax.text(0.03, 0.03, 'L', transform=ax.transAxes, color='w', fontsize=FS_SMALL)
        ax.text(0.97, 0.03, 'R', transform=ax.transAxes, color='w', fontsize=FS_SMALL, ha='right')


def gene_line(fig, x, y, gene, rest, size, weight='normal'):
    """italic lower-case gene name followed by upright text, as two separate text objects"""
    t = fig.text(x, y, gene.lower(), fontsize=size, style='italic', weight=weight, va='bottom', color=mf.INK)
    bb = t.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.text(bb.x1, y, rest, fontsize=size, weight=weight, va='bottom', color=mf.INK)


def legend(fig, y):
    """Colour legend (marmoset A, marmoset B, both) at the top left, at figure height y."""
    h = [Line2D([], [], marker='s', ls='', color=mf.MAG, ms=5, label='marmoset A (p ≥ 0.5)'),
         Line2D([], [], marker='s', ls='', color=mf.GRN, ms=5, label='marmoset B (p ≥ 0.5)'),
         Line2D([], [], marker='s', ls='', color='white', mec='#999999', ms=5, label='both')]
    fig.legend(handles=h, loc='upper left', ncol=3, frameon=False, fontsize=FS_SMALL, bbox_to_anchor=(0.0, y),
               handletextpad=0.2, columnspacing=1.2, borderaxespad=0.2)


def mm(k, n):
    """Position (mm) of slice k of n slices, relative to the centre of the volume."""
    return (k - n / 2) * base.VOX_MM


def sid(m):
    """Map id: the part of the map folder name after '_1Y_' (<marmoset number>-<compartment>)."""
    return m.split('_1Y_')[1]


def sid_qc(m):
    """Map id, followed by the QC issue text if the map is flagged."""
    return f'{sid(m)}; {QC_LABEL[m]}' if m in QC_LABEL else sid(m)


def pct(info, m):
    """Voxels of map m with p >= 0.5 as a percentage of the brain domain."""
    return 100 * info.loc[m, 'n_vox_t50'] / mf.N_DOM


def save(fig, path):
    """Save the figure as pdf, svg and png (300 dpi) and close it."""
    for ext in EXTS:
        fig.savefig(f'{path}.{ext}', dpi=300)
    plt.close(fig)


def pair_figure(p, a3, b3, ks, ctx, info):
    """Figure of one pair -> pairs/<gene>: rows = the coronal slices ks (anterior on top), columns = marmoset A | B |
    overlay. a3, b3: binarised maps; ctx = (brain domain, region outlines, crop)."""
    dom3, edge3, crop = ctx
    cols = [('A', f'A: {mf.full_id(p.mid_a)} ({sid_qc(p.map_a)})', COL_A),
            ('B', f'B: {mf.full_id(p.mid_b)} ({sid_qc(p.map_b)})', COL_B),
            ('AB', 'overlay', mf.INK)]
    fig, axes = plt.subplots(3, 3, figsize=(5.2, 4.6), gridspec_kw=dict(wspace=0.03, hspace=0.05,
                             left=0.08, right=0.99, top=0.86, bottom=0.01))
    for r, k in enumerate(ks):
        # coronal slice k, cropped; transposed so that L/R (axis 0) is horizontal and D/V (axis 2) vertical
        t = lambda v: v[:, k, :][crop].T
        for c, (w, title, col) in enumerate(cols):
            ax = axes[r, c]
            draw(ax, panel(t(a3), t(b3), t(dom3), t(edge3), w), lr=(r == 0 and c == 0))
            if r == 0:
                ax.set_title(title, fontsize=FS_MID, color=col, pad=2)
        axes[r, 0].set_ylabel(f'slice {k}\n({mm(k, a3.shape[1]):+.1f} mm)', fontsize=FS_SMALL, color=mf.INK,
                              labelpad=2)
    fig.text(0.005, 0.5, 'anterior  →  posterior', rotation=270, va='center', fontsize=FS_SMALL, color=mf.INK2)
    gene_line(fig, 0.01, 0.955, p.gene, f'   ({pct(info, p.map_a):.1f}% / {pct(info, p.map_b):.1f}% of brain expressing)',
              FS_BIG, weight='bold')
    legend(fig, 0.95)
    save(fig, os.path.join(FIG, 'pairs', p.gene.lower()))


def combined(sub, name, maps, ctx, info):
    """Figure with one row per pair of sub -> <name>: three coronal levels (anterior on the left), each shown as
    marmoset A | B | overlay. maps: {gene: (a3, b3, ks)}."""
    dom3, edge3, crop = ctx
    sub = sub.reset_index(drop=True)
    row_h = 1.12
    H = row_h * len(sub) + 0.55
    fig = plt.figure(figsize=(7.2, H))
    outer = fig.add_gridspec(len(sub), 3, wspace=0.06, hspace=0.62, left=0.01, right=0.99,
                             top=1 - 0.62 / H, bottom=0.01)
    for i, p in sub.iterrows():
        a3, b3, ks = maps[p.gene]
        for s, k in enumerate(ks):
            g = outer[i, s].subgridspec(1, 3, wspace=0.02)
            t = lambda v: v[:, k, :][crop].T
            for c, w in enumerate(['A', 'B', 'AB']):
                ax = fig.add_subplot(g[c])
                draw(ax, panel(t(a3), t(b3), t(dom3), t(edge3), w), lr=(i == 0 and s == 0 and c == 0))
                if c == 1:      # section label centred over its group of three panels
                    ax.set_title(f'slice {k} ({mm(k, a3.shape[1]):+.1f} mm)', fontsize=FS_SMALL, color=mf.INK2,
                                 pad=1.5)
                if i == 0:
                    ax.text(0.5, 1.0 + 0.30, {'A': 'marmoset A', 'B': 'marmoset B', 'AB': 'overlay'}[w],
                            transform=ax.transAxes, ha='center', va='bottom', fontsize=FS_SMALL,
                            color={'A': COL_A, 'B': COL_B, 'AB': mf.INK}[w])
        bb = outer[i, 0].get_position(fig)
        gene_line(fig, 0.01, bb.y1 + (0.30 if i == 0 else 0.13) / H, p.gene,
                  f'   A: {mf.full_id(p.mid_a)} ({sid_qc(p.map_a)}), {pct(info, p.map_a):.1f}%   ·   '
                  f'B: {mf.full_id(p.mid_b)} ({sid_qc(p.map_b)}), {pct(info, p.map_b):.1f}% of brain', FS_MID)
    legend(fig, 1.0)
    fig.text(0.99, 1 - 0.06 / H, 'anterior  →  posterior', ha='right', va='top', fontsize=FS_SMALL, color=mf.INK2)
    save(fig, os.path.join(FIG, name))


def main():
    """Make the figure of every pair, coronal_slices_used.csv and the two combined figures."""
    os.makedirs(os.path.join(FIG, 'pairs'), exist_ok=True)
    pairs = pd.read_csv(os.path.join(OUT, 'duplicate_gene_pairs.csv'), dtype=str)
    pairs = pairs[~pairs.gene.isin(EXCLUDE)].reset_index(drop=True)
    info = pd.read_csv(os.path.join(OUT, 'maps_used.csv')).set_index('map')
    lr = pd.read_csv(os.path.join(OUT, 'lr_all_maps.csv'))
    keep = set(lr['map'][lr.lr_dice_t50 >= LR_MIN])

    # brain domain, outlines of the coarse regions, and the crop of the coronal panels
    D = mf.D
    dom3 = D.vol
    reg3 = np.full(D.shape, len(base.REGION_NAMES) - 1, np.int8)
    for r, labels in enumerate(base.COARSE.values()):
        reg3[np.isin(D.atlas, labels)] = r
    edge3 = mf.region_edges(reg3, dom3)
    proj = dom3.any(1)          # crop coronal panels (axis0 = L/R, axis2 = D/V) to the brain bounding box
    x = np.flatnonzero(proj.any(1)); z = np.flatnonzero(proj.any(0))
    crop = (slice(max(0, x[0] - 3), x[-1] + 4), slice(max(0, z[0] - 3), z[-1] + 4))
    ctx = (dom3, edge3, crop)

    # per pair: binarise the two maps (p >= 0.5), choose the slices, draw the pair figure
    maps, rows = {}, []
    for _, p in pairs.iterrows():
        a3 = base.load_map(p.map_a) >= 128
        b3 = base.load_map(p.map_b) >= 128
        ks = coronal_levels(a3, b3)
        maps[p.gene] = (a3, b3, ks)
        pair_figure(p, a3, b3, ks, ctx, info)
        rows.append(dict(gene=p.gene, map_a=p.map_a, map_b=p.map_b,
                         coronal_slices_anterior_first=' '.join(map(str, ks)),
                         lr_pass=p.map_a in keep and p.map_b in keep))
        print('done', p.gene, ks, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(FIG, 'coronal_slices_used.csv'), index=False)

    # combined figures: pairs without a flagged map first, then the flagged pairs in the order of BOTTOM
    clean = pairs[~pairs.map_a.isin(QC_LABEL) & ~pairs.map_b.isin(QC_LABEL)]
    flagged = pairs.set_index('gene').loc[[g for g in BOTTOM if g in set(pairs.gene)]].reset_index()
    combined(pd.concat([clean, flagged[flagged.gene == 'CDH2']]), 'S_coronal', maps, ctx, info)
    combined(pd.concat([clean, flagged]), 'S_coronal_incl_cdh8_iapp', maps, ctx, info)


if __name__ == '__main__':
    main()

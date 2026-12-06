#!/usr/bin/env python
"""
Supplementary figures for the inter-individual consistency analysis.

  figures/S_summary.(pdf|png)        whole-brain Dice, volume-matched Dice, 95th-pct distance:
                                     different-gene null vs same gene in 2 animals vs L/R of the same map
  figures/S_pairs_all.(pdf|png)      one row per duplicate gene pair (9 rows)
  figures/S_pairs_concordant.(pdf|png), S_pairs_discordant.(pdf|png)
                                     the same rows in two figures (the genes listed in main() / the other genes)
  figures/pairs/<GENE>.(pdf|png)     the same row as a stand-alone figure

Each pair row: single coronal, sagittal and axial slices through the BMCR volume, showing the two maps
binarised at p >= 0.5 (magenta = marmoset A, green = marmoset B, white = both) over the brain domain with
coarse atlas region outlines. Slices are chosen per pair and orientation as the slice with the most expressing
voxels (either map); the sagittal slice is taken from the left hemisphere. Right: the pair's three scores
(diamond) against its different-gene null (grey dots) and the L/R value of each of its two maps (open circles).

Reads outputs/*.csv written by duplicate_gene_consistency.py + volume_matched_metrics.py.

--lr-min T  keep only maps whose own L/R Dice (outputs/lr_all_maps.csv, lr_quality_filter.py) is >= T, in the
            same-gene pairs, the null and the L/R reference alike; the null is further restricted to the animal
            pairs that still have a duplicate. Writes to figures/lr_filtered_<T>/ (the unfiltered figures in
            figures/ are not overwritten).
Array axes (checked with atlas label centroids): axis0 low = left, axis1 low = posterior, axis2 low = ventral.
Positions in mm are relative to the centre of the volume (0.1 mm voxels).

Run:  python make_figures.py [--lr-min T]     (after duplicate_gene_consistency.py and volume_matched_metrics.py;
                                               --lr-min also needs lr_quality_filter.py)
"""
import argparse, os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import duplicate_gene_consistency as base  # noqa: E402

OUT = base.OUT_DEFAULT
FIG = os.path.join(os.path.dirname(OUT), 'figures')

plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 7, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42})
INK, INK2, GRID = '#222222', '#666666', '#dddddd'
C_SAME = '#2a78d6'      # same gene, two animals
C_NULL = '#b5b5b5'      # different-gene null
C_LR = '#222222'        # L/R reference (open marker)
MAG, GRN = np.array([1.0, 0.0, 1.0]), np.array([0.0, 0.85, 0.0])

# column of the comparison tables, axis label, axis limits (None = log axis from 0.1 to 25 mm)
METRICS = [('dice_t50', 'Dice (p ≥ 0.5)', (0, 1)),
           ('vm_dice', 'Volume-matched Dice', (0, 1)),
           ('dist_p95_t50', '95th-pct distance (mm, log)', None)]


def full_id(m):
    """Marmoset ID from its number: '329' -> 'R00_0329', any other number -> 'R08_0<number>'."""
    return f'R00_0{m}' if m == '329' else f'R08_0{m}'


def load_tables():
    """-> (w, pairs). w: the whole-brain rows of all_comparisons.csv with vm_dice of
    all_comparisons_volume_matched.csv added; pairs: duplicate_gene_pairs.csv."""
    a = pd.read_csv(os.path.join(OUT, 'all_comparisons.csv'), dtype={'mid_a': str, 'mid_b': str})
    v = pd.read_csv(os.path.join(OUT, 'all_comparisons_volume_matched.csv'), dtype={'mid_a': str, 'mid_b': str})
    w = a[a.region == 'Whole brain'].merge(v[v.region == 'Whole brain'][['kind', 'map_a', 'map_b', 'vm_dice']],
                                           on=['kind', 'map_a', 'map_b'])
    pairs = pd.read_csv(os.path.join(OUT, 'duplicate_gene_pairs.csv'), dtype=str)
    return w, pairs


# --------------------------------------------------------------------------- slices
def region_edges(reg3, dom3):
    """boundaries between coarse regions (and brain outline) as a boolean volume"""
    lab = np.where(dom3, reg3.astype(np.int16) + 1, 0)
    e = np.zeros(lab.shape, bool)
    for ax in range(3):
        d = np.diff(lab, axis=ax) != 0
        sl = [slice(None)] * 3; sl[ax] = slice(1, None)
        e[tuple(sl)] |= d
    return e


def overlay(a2, b2, dom2, edge2):
    """RGB image of a slice. Grey levels: outside the brain 0.04, brain domain 0.22, region outlines 0.45.
    Map A magenta, map B green, both white. All arguments are 2D boolean arrays."""
    img = np.full(a2.shape + (3,), 0.04)
    img[dom2] = 0.22
    img[edge2] = 0.45
    img[a2] = MAG
    img[b2] = GRN
    img[a2 & b2] = 1.0
    return img


def pick_slices(a3, b3):
    """Slice index per orientation with the most voxels expressing in either map: coronal (axis 1), sagittal
    (axis 0, first half only) and axial (axis 2)."""
    u = a3 | b3
    half = u.shape[0] // 2
    return dict(coronal=int(np.argmax(u.sum((0, 2)))),
                sagittal=int(np.argmax(u[:half].sum((1, 2)))),
                axial=int(np.argmax(u.sum((0, 1)))))


def draw_slices(fig, spec, a3, b3, dom3, edge3, labels=True):
    """Draw the coronal, sagittal and axial slice of a pair side by side into spec, each with its slice number (and,
    with labels=True, the view name and the position in mm) and orientation letters."""
    s = pick_slices(a3, b3)
    views = [('coronal', lambda v: v[:, s['coronal'], :].T, 'coronal'),
             ('sagittal', lambda v: v[s['sagittal'], :, :].T, 'sagittal (left hemisphere)'),
             ('axial', lambda v: v[:, :, s['axial']].T, 'axial')]
    widths = [a3.shape[0], a3.shape[1], a3.shape[0]]
    gs = GridSpecFromSubplotSpec(1, 3, subplot_spec=spec, width_ratios=widths, wspace=0.03)
    pos = {'coronal': ('y', s['coronal'], 1), 'sagittal': ('x', s['sagittal'], 0), 'axial': ('z', s['axial'], 2)}
    for i, (name, take, title) in enumerate(views):
        ax = fig.add_subplot(gs[i])
        ax.imshow(overlay(take(a3), take(b3), take(dom3), take(edge3)), origin='lower', interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        _, k, axis = pos[name]
        mm = (k - a3.shape[axis] / 2) * base.VOX_MM
        ax.text(0.02, 0.97, f'{title}\nslice {k} ({mm:+.1f} mm)' if labels else f'slice {k}',
                transform=ax.transAxes, va='top', ha='left', color='w', fontsize=5.5,
                bbox=dict(boxstyle='square,pad=0.15', fc='black', ec='none', alpha=0.75))
        if name == 'coronal':
            ax.text(0.03, 0.03, 'L', transform=ax.transAxes, color='w', fontsize=6)
            ax.text(0.97, 0.03, 'R', transform=ax.transAxes, color='w', fontsize=6, ha='right')
        if name == 'sagittal':
            ax.text(0.03, 0.03, 'P', transform=ax.transAxes, color='w', fontsize=6)
            ax.text(0.97, 0.03, 'A', transform=ax.transAxes, color='w', fontsize=6, ha='right')
        if name == 'axial':
            ax.text(0.03, 0.03, 'L', transform=ax.transAxes, color='w', fontsize=6)
            ax.text(0.97, 0.03, 'R', transform=ax.transAxes, color='w', fontsize=6, ha='right')


def draw_metric_strips(fig, spec, w, p, show_legend=False, legend_y=0.92):
    """Draw one strip per metric of METRICS into spec: the value of pair p (diamond), its different-gene null (grey
    dots, random vertical jitter) and the L/R value of each of its two maps (open circles)."""
    nul = w[(w.kind == 'null_diff_gene') & (w.mid_a == p.mid_a) & (w.mid_b == p.mid_b)]
    same = w[(w.kind == 'same_gene') & (w.gene_a == p.gene)].iloc[0]
    lr = w[(w.kind == 'lr_same_map') & w.map_a.isin([p.map_a, p.map_b])]
    gs = GridSpecFromSubplotSpec(3, 1, subplot_spec=spec, hspace=1.3)
    rng = np.random.default_rng(0)
    for i, (m, lab, lim) in enumerate(METRICS):
        ax = fig.add_subplot(gs[i])
        y = rng.uniform(-0.25, 0.25, len(nul))
        ax.scatter(nul[m], y, s=4, color=C_NULL, linewidths=0, zorder=1)
        ax.scatter(lr[m], [0, 0], s=22, facecolors='none', edgecolors=C_LR, linewidths=0.8, zorder=3)
        ax.scatter([same[m]], [0], s=34, marker='D', color=C_SAME, edgecolors='w', linewidths=0.8, zorder=4)
        if lim:
            ax.set_xlim(*lim)
        else:
            ax.set_xscale('log'); ax.set_xlim(0.1, 25)
            ax.set_xticks([0.1, 1, 10]); ax.set_xticklabels(['0.1', '1', '10'])
        ax.set_ylim(-0.6, 0.6); ax.set_yticks([])
        for sp in ['left', 'right', 'top']: ax.spines[sp].set_visible(False)
        ax.spines['bottom'].set_color(INK2); ax.tick_params(colors=INK2, labelsize=5.5, length=2, pad=1)
        short = {'dice_t50': 'Dice (p ≥ 0.5)', 'vm_dice': 'Volume-matched Dice', 'dist_p95_t50': '95th-pct dist. (mm)'}[m]
        ax.set_title(f'{short}: {same[m]:.2f}', fontsize=6, color=INK, loc='left', pad=2)
        if lim:
            ax.set_xticks([0, 0.5, 1])
    if show_legend:
        h = [Line2D([], [], marker='D', ls='', color=C_SAME, markeredgecolor='w', ms=5, label='same gene, 2 animals'),
             Line2D([], [], marker='o', ls='', mfc='none', mec=C_LR, ms=5, label='L vs mirrored R, same map'),
             Line2D([], [], marker='o', ls='', color=C_NULL, ms=3, label='different genes, same 2 animals')]
        fig.legend(handles=h, loc='upper left', ncol=3, frameon=False, fontsize=6, bbox_to_anchor=(0.0, legend_y),
                   handletextpad=0.2, columnspacing=1.2, borderaxespad=0)


def pair_title(p, info):
    """Title of a pair: gene, the two marmosets with their map ids, and the % of the brain domain with p >= 0.5 in
    each map."""
    pa = 100 * info.loc[p.map_a, 'n_vox_t50'] / N_DOM
    pb = 100 * info.loc[p.map_b, 'n_vox_t50'] / N_DOM
    return (f'{p.gene}   magenta: {full_id(p.mid_a)} ({p.map_a.split("_1Y_")[1]}), {pa:.1f}% of brain   ·   '
            f'green: {full_id(p.mid_b)} ({p.map_b.split("_1Y_")[1]}), {pb:.1f}% of brain')


# --------------------------------------------------------------------------- summary
def summary_figure(w, pairs):
    """S_summary: one panel per metric of METRICS with a box plot (box = quartiles, whiskers = 5th and 95th
    percentile) and the single values of the three groups; the same-gene pairs are labelled with the gene name."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    groups = [('null_diff_gene', 'Different genes,\nsame 2 animals'),
              ('same_gene', 'Same gene,\n2 animals'),
              ('lr_same_map', 'Same map,\nL vs mirrored R')]
    rng = np.random.default_rng(1)
    for ax, (m, lab, lim) in zip(axes, METRICS):
        for x, (kind, _) in enumerate(groups):
            d = w[w.kind == kind]
            vals = d[m].dropna().values
            ax.boxplot(vals, positions=[x], widths=0.5, showfliers=False, whis=(5, 95),
                       medianprops=dict(color=INK, lw=1), boxprops=dict(color=INK2, lw=0.6),
                       whiskerprops=dict(color=INK2, lw=0.6), capprops=dict(color=INK2, lw=0.6))
            if kind == 'null_diff_gene':
                ax.scatter(x + rng.uniform(-0.2, 0.2, len(vals)), vals, s=3, color=C_NULL, linewidths=0, zorder=0)
            elif kind == 'lr_same_map':
                ax.scatter(x + rng.uniform(-0.12, 0.12, len(vals)), vals, s=14, facecolors='none',
                           edgecolors=C_LR, linewidths=0.7, zorder=3)
            else:
                ax.scatter(np.full(len(vals), x), vals, s=26, marker='D', color=C_SAME, edgecolors='w',
                           linewidths=0.7, zorder=4)
                # direct labels with leader lines, spread evenly in (log-)y to avoid collisions
                order = d.dropna(subset=[m]).sort_values(m)
                tr = (np.log10 if not lim else (lambda z: z)); inv = ((lambda z: 10 ** z) if not lim else (lambda z: z))
                lo, hi = (tr(0.1), tr(25)) if not lim else lim
                ys = tr(order[m].values.astype(float))
                gap = 0.065 * (hi - lo)
                pos = ys.copy()
                for k in range(1, len(pos)):
                    pos[k] = max(pos[k], pos[k - 1] + gap)
                over = pos[-1] - (hi - 0.02 * (hi - lo))
                if over > 0:
                    pos -= over
                    for k in range(len(pos) - 2, -1, -1):
                        pos[k] = min(pos[k], pos[k + 1] - gap)
                for (_, r), yv, yt in zip(order.iterrows(), ys, pos):
                    ax.plot([x + 0.08, x + 0.33], [inv(yv), inv(yt)], lw=0.4, color='#999999', zorder=2)
                    ax.text(x + 0.36, inv(yt), r.gene_a, fontsize=5, va='center', color=INK2)
        ax.set_xticks(range(3)); ax.set_xticklabels([g[1] for g in groups], fontsize=6)
        ax.set_xlim(-0.5, 2.5)
        if lim:
            ax.set_ylim(*lim)
        else:
            ax.set_yscale('log'); ax.set_ylim(0.1, 25)
            ax.set_yticks([0.1, 0.3, 1, 3, 10]); ax.set_yticklabels(['0.1', '0.3', '1', '3', '10'])
        ax.set_title(lab, fontsize=7, loc='left')
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        for sp in ['right', 'top']: ax.spines[sp].set_visible(False)
    axes[2].text(0.98, 0.98, 'lower = better', transform=axes[2].transAxes, ha='right', va='top', fontsize=5.5, color=INK2)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG, f'S_summary.{ext}'), dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- main
# brain domain, loaded when this module is imported (make_coronal_figures.py uses it too); N_DOM = its number of voxels
D = base.Domain()
N_DOM = len(D.idx)


def apply_lr_filter(w, pairs, t):
    """Keep only the maps with L/R Dice >= t (outputs/lr_all_maps.csv): comparisons with a dropped map are removed, and
    the null and the L/R reference are restricted to the pairs that remain. Returns (w, pairs)."""
    lr = pd.read_csv(os.path.join(OUT, 'lr_all_maps.csv'))
    keep = set(lr['map'][lr.lr_dice_t50 >= t])
    w = w[w.map_a.isin(keep) & w.map_b.str.replace(' (mirrored)', '', regex=False).isin(keep)]
    pairs = pairs[pairs.map_a.isin(keep) & pairs.map_b.isin(keep)]
    mp_keep = set(zip(pairs.mid_a, pairs.mid_b))
    is_null = w.kind == 'null_diff_gene'
    in_mp = pd.Series([(x, y) in mp_keep for x, y in zip(w.mid_a, w.mid_b)], index=w.index)
    w = w[(~is_null | in_mp) & ((w.kind != 'same_gene') | w.gene_a.isin(pairs.gene))
          & ((w.kind != 'lr_same_map') | w.map_a.isin(set(pairs.map_a) | set(pairs.map_b)))]
    print(f'L/R >= {t}: {len(pairs)} pairs; n same/null/lr =',
          [(w.kind == k).sum() for k in ('same_gene', 'null_diff_gene', 'lr_same_map')])
    return w, pairs.reset_index(drop=True)


def main():
    """Make the summary figure, one figure per pair and the combined figures."""
    global FIG
    ap = argparse.ArgumentParser(); ap.add_argument('--lr-min', type=float, default=None)
    args = ap.parse_args()
    w, pairs = load_tables()
    if args.lr_min is not None:
        w, pairs = apply_lr_filter(w, pairs, args.lr_min)
        FIG = os.path.join(FIG, f'lr_filtered_{args.lr_min:g}')
    os.makedirs(os.path.join(FIG, 'pairs'), exist_ok=True)
    info = pd.read_csv(os.path.join(OUT, 'maps_used.csv')).set_index('map')
    summary_figure(w, pairs)

    # brain domain and outlines of the coarse regions
    dom3 = D.vol
    reg3 = np.full(D.shape, len(base.REGION_NAMES) - 1, np.int8)
    for r, labels in enumerate(base.COARSE.values()):
        reg3[np.isin(D.atlas, labels)] = r
    edge3 = region_edges(reg3, dom3)

    maps = {}
    for _, p in pairs.iterrows():
        a3 = base.load_map(p.map_a) >= 128
        b3 = base.load_map(p.map_b) >= 128
        maps[p.gene] = (a3, b3)
        # stand-alone figure
        f = plt.figure(figsize=(7.2, 2.15))
        g = f.add_gridspec(1, 2, width_ratios=[4.3, 1.0], wspace=0.08, top=0.78, bottom=0.08, left=0.01, right=0.99)
        draw_slices(f, g[0], a3, b3, dom3, edge3)
        draw_metric_strips(f, g[1], w, p, show_legend=True, legend_y=0.885)
        f.text(0.01, 0.97, pair_title(p, info), fontsize=6.5, va='top', color=INK)
        for ext in ('pdf', 'png'):
            f.savefig(os.path.join(FIG, 'pairs', f'{p.gene}.{ext}'), dpi=300)
        plt.close(f)
        print('done', p.gene, flush=True)

    # combined figures: all pairs, and split into concordant / discordant (fits one page each)
    concordant = ['CACNG7', 'CERK', 'CPLX3', 'GRIN2A', 'KCNQ5']
    combined(pairs, 'S_pairs_all', maps, w, info, dom3, edge3)
    combined(pairs[pairs.gene.isin(concordant)], 'S_pairs_concordant', maps, w, info, dom3, edge3)
    combined(pairs[~pairs.gene.isin(concordant)], 'S_pairs_discordant', maps, w, info, dom3, edge3)


def combined(sub, name, maps, w, info, dom3, edge3):
    """Figure with one row per pair of sub (slices and metric strips) and one legend -> figures/<name>.(pdf|png)."""
    sub = sub.reset_index(drop=True)
    row_h = 1.75
    H = row_h * len(sub) + 0.35
    big = plt.figure(figsize=(7.2, H))
    gbig = big.add_gridspec(len(sub), 2, width_ratios=[4.3, 1.0], hspace=0.55, wspace=0.08,
                            top=1 - 0.45 / H, bottom=0.02, left=0.01, right=0.99)
    for i, p in sub.iterrows():
        a3, b3 = maps[p.gene]
        draw_slices(big, gbig[i, 0], a3, b3, dom3, edge3, labels=(i == 0))
        draw_metric_strips(big, gbig[i, 1], w, p, show_legend=False)
        bb = gbig[i, 0].get_position(big)
        big.text(0.01, bb.y1 + 0.004, pair_title(p, info), fontsize=6, va='bottom', color=INK)
    h = [Line2D([], [], marker='D', ls='', color=C_SAME, markeredgecolor='w', ms=5, label='same gene, 2 animals'),
         Line2D([], [], marker='o', ls='', mfc='none', mec=C_LR, ms=5, label='L vs mirrored R, same map'),
         Line2D([], [], marker='o', ls='', color=C_NULL, ms=3, label='different genes, same 2 animals'),
         Line2D([], [], marker='s', ls='', color=MAG, ms=5, label='marmoset A (p ≥ 0.5)'),
         Line2D([], [], marker='s', ls='', color=GRN, ms=5, label='marmoset B'),
         Line2D([], [], marker='s', ls='', color='#dddddd', mec='#999999', ms=5, label='both')]
    big.legend(handles=h, loc='upper left', ncol=6, frameon=False, fontsize=6, bbox_to_anchor=(0.0, 1.0),
               handletextpad=0.2, columnspacing=1.0, borderaxespad=0.2)
    for ext in ('pdf', 'png'):
        big.savefig(os.path.join(FIG, f'{name}.{ext}'), dpi=300)
    plt.close(big)


if __name__ == '__main__':
    main()

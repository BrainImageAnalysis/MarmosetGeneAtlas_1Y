"""Decay-model figures for the CGE supplement (manuscript style: Arial 6-8 pt, text kept as text).

Run:
    cd 1_CGE/CODE
    ~/.venvs/shimogori-cge/bin/python make_model_figures.py

Reads only saved outputs (nothing is refitted except the curves drawn, which use the same cge_core.fit_model as the
pipeline): RESDIR/cache/anat_stpt300.npz and RESDIR/<parcellation>/tables/T2_model_comparison.csv
(RESDIR = OUTPUTS/onestack; the environment variable CGE_RESDIR overrides).

Writes, png 600 dpi + svg + pdf:
    VIS/onestack/model_comparison/   (CGE_FIGDIR overrides VIS/onestack)
      S6_model_comparison_eight_models    all eight decay models: (a) fits over the parcel pairs, (b) ΔAIC and ΔQAIC
      supp_cge_models_panel               the three models kept in the text: (a) fits, (b) residuals of the 20 binned means
      supp_cge_models_qaic_three_models   ΔQAIC of the three models across boundary-respecting parcellations, relative to the
                                          best of the three (F4 of make_figures.py is relative to the best of all eight;
                                          identical wherever one of the three is best overall)
Naming: the distance model A d^-γ + f0 is called "power-law decay" throughout, to keep it apart from the power-law
(allometric) scaling of λ with brain size in Fig. 3b.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cge_core as cg                                          # noqa: E402

ROOT1 = os.path.normpath(os.path.join(HERE, '..')) + '/'
RESDIR = os.environ.get('CGE_RESDIR', ROOT1 + 'OUTPUTS/onestack')   # results folder of the pipeline
OUT = os.environ.get('CGE_FIGDIR', ROOT1 + 'VIS/onestack') + '/model_comparison'
PRIMARY = 'anat_stpt300'
PRIM = dict(norm='gene_z', pca_var=None)                       # primary CGE definition (as PRIM in make_figures.py)
MM = 1 / 25.4                                                  # inches per mm: figure sizes below are given in mm

matplotlib.rcParams.update({
    'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans'],
    'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'legend.fontsize': 6, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'lines.linewidth': 1.0, 'legend.frameon': False,
    'axes.spines.top': False, 'axes.spines.right': False, 'mathtext.default': 'regular',
})

# name, colour, line style, width, z-order
STYLE = {
    'exp3':    ('exponential + offset (reported)', '#d62728', '-', 1.25, 5),
    'strexp4': ('stretched exponential + offset', '#ff7f0e', '--', 1.0, 4),
    'pow3':    ('power-law decay + offset', '#1f77b4', ':', 1.25, 4),
    'gauss3':  ('Gaussian + offset', '#7f7f7f', '-', 0.75, 3),
    'exp2':    ('exponential, no offset', '#8c564b', '--', 0.75, 3),
    'pow2':    ('power-law decay, no offset', '#9467bd', '--', 0.75, 3),
    'log2':    ('logarithmic', '#2ca02c', '-.', 0.75, 3),
    'lin2':    ('linear', '#bcbd22', '-.', 0.75, 3),
}
KEPT = ['exp3', 'strexp4', 'pow3']                             # the three models kept in the text
ALL = ['exp3', 'strexp4', 'pow3', 'gauss3', 'log2', 'exp2', 'pow2', 'lin2']   # all eight models, in legend order

# x-axis names of the boundary-respecting parcellations; ORDER = their order on the axis
NICE = {'anat_stpt300': 'STPT 300 (primary)', 'anat_stpt200': 'STPT 200', 'anat_bma300': 'BMA 300', 'anat_bma200': 'BMA 200',
        'anat_mbm300': 'MBM 300', 'anat_mbm200': 'MBM 200', 'anat_mbca300': 'MBCA 300 (cortex)', 'anat_mbca200': 'MBCA 200 (cortex)',
        'anat_stpt300_cortex': 'STPT 300, cortex subset', 'anat_stpt300_subcortex': 'STPT 300, subcortex subset',
        'anat_stpt_cortex300': 'STPT cortex only, 300', 'anat_stpt_subcortex300': 'STPT subcortex only, 300'}
ORDER = list(NICE)


def save(fig, name):
    """write the figure as png (600 dpi), svg and pdf into OUT, name the font Arial in the svg, close the figure"""
    for ext, kw in [('png', dict(dpi=600)), ('svg', {}), ('pdf', {})]:
        fig.savefig(f'{OUT}/{name}.{ext}', facecolor='white', **kw)
    p = f'{OUT}/{name}.svg'
    s = open(p).read()
    open(p, 'w').write(s.replace("'Liberation Sans'", 'Arial').replace('"Liberation Sans"', 'Arial').replace('Liberation Sans', 'Arial'))
    plt.close(fig)
    print('wrote', name)


def letter(ax, s, dx=-0.13):
    """panel letter `s` above the top left corner of `ax` (dx = horizontal position in axes fractions)"""
    ax.text(dx, 1.04, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='left')


def data():
    """Pairs of the primary parcellation (dd = distance in mm, cc = CGE), the fit of every model in ALL to them, and
    the model table T2 of the primary run. Stops if the exp3 λ fitted here differs from the one in T2."""
    d = dict(np.load(f'{RESDIR}/cache/{PRIMARY}.npz', allow_pickle=True))
    C, _ = cg.cge_matrix(d['G'], d['vol'], **PRIM)
    dd, cc, _ = cg.pairs(C, cg.centroid_distances(d['comw']))
    fits = {m: cg.fit_model(dd, cc, m) for m in ALL}
    T2 = pd.read_csv(f'{RESDIR}/{PRIMARY}/tables/T2_model_comparison.csv').set_index('model')
    lam = fits['exp3']['theta']
    assert abs(lam - T2.loc['exp3', 'theta']) < 1e-6, (lam, T2.loc['exp3', 'theta'])   # same fit as the pipeline
    return dd, cc, fits, T2


def fits_panel(ax, dd, cc, fits, models, legend_loc='upper right'):
    """all pairs (grey), mean CGE in 20 distance bins (black) and the fitted curve of each model in `models`"""
    ax.scatter(dd, cc, s=0.3, c='#d9d9d9', lw=0, rasterized=True, zorder=1)
    xb, yb, _, _ = cg.binned(dd, cc, 20)
    ax.plot(xb, yb, 'o', ms=2.5, mfc='k', mec='k', zorder=6, label='mean CGE, 20 distance bins')
    xx = np.linspace(max(dd.min(), 0.5), dd.max(), 400)
    for m in models:
        lab, c, ls, lw, z = STYLE[m]
        ax.plot(xx, fits[m]['f'](xx), color=c, ls=ls, lw=lw, zorder=z, label=lab)
    ax.set_xlim(0, 25); ax.set_ylim(-0.6, 1.0)
    ax.set_xlabel('Distance between parcel centroids (mm)'); ax.set_ylabel('CGE')
    ax.legend(loc=legend_loc, handlelength=2.6, borderaxespad=0.2)


def fig_S6(dd, cc, fits, T2):
    """S6_model_comparison_eight_models: (a) fits of all eight models, (b) ΔAIC and ΔQAIC of each model (from T2),
    models sorted by ΔQAIC"""
    fig = plt.figure(figsize=(180 * MM, 72 * MM))
    a = fig.add_axes([0.065, 0.16, 0.40, 0.76]); b = fig.add_axes([0.70, 0.16, 0.28, 0.68])
    fits_panel(a, dd, cc, fits, ALL)
    letter(a, 'a', -0.14)
    q = T2.loc[ALL]
    dq = q.QAIC - q.QAIC.min(); da = q.AIC - q.AIC.min()
    order = dq.sort_values().index
    y = np.arange(len(order)); h = 0.38
    b.barh(y - h / 2, da[order], h, color='#bdbdbd', label='ΔAIC (pairs treated as independent)')
    b.barh(y + h / 2, dq[order], h, color=[STYLE[m][1] for m in order], label='ΔQAIC (corrected for dependent pairs)')
    b.set_yticks(y); b.set_yticklabels([STYLE[m][0] for m in order]); b.invert_yaxis()
    b.set_xscale('symlog', linthresh=1); b.set_xlim(0, 1e4)
    b.set_xticks([0, 1, 10, 100, 1000, 10000]); b.set_xticklabels(['0', '1', '10', '100', '1,000', '10,000'])
    b.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    b.set_xlabel('Difference from best model (0 = best)')
    for yi, m in zip(y, order):
        b.text(max(dq[m], 0) * 1.15 + 0.08, yi + h / 2, f'{dq[m]:.1f}', va='center', fontsize=6)
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(color='#bdbdbd', label='ΔAIC (pairs as independent)'),
                      Patch(color='#525252', label='ΔQAIC (dependence-corrected)')],
             loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=1, borderaxespad=0.2, handlelength=1.2)
    letter(b, 'b', -0.62); b.texts[-1].set_y(1.16)
    save(fig, 'S6_model_comparison_eight_models')


def fig_panel(dd, cc, fits):
    """supp_cge_models_panel: (a) fits of the three models in KEPT, (b) their residuals at the 20 binned means"""
    fig = plt.figure(figsize=(180 * MM, 68 * MM))
    a = fig.add_axes([0.065, 0.17, 0.40, 0.75]); b = fig.add_axes([0.575, 0.17, 0.405, 0.75])
    fits_panel(a, dd, cc, fits, KEPT)
    letter(a, 'a', -0.14)
    xb, yb, _, _ = cg.binned(dd, cc, 20)
    b.axhline(0, color='k', lw=0.5)
    for m in KEPT:
        lab, c, ls, lw, z = STYLE[m]
        b.plot(xb, yb - fits[m]['f'](xb), color=c, ls=ls, lw=lw, marker='o', ms=2.5, label=lab, zorder=z)
    b.set_xlim(0, 25)
    b.set_xlabel('Distance between parcel centroids (mm)'); b.set_ylabel('Binned mean CGE − model')
    b.legend(loc='upper center', handlelength=2.6, ncol=1, borderaxespad=0.2)
    letter(b, 'b', -0.15)
    save(fig, 'supp_cge_models_panel')


def fig_qaic():
    """supp_cge_models_qaic_three_models: ΔQAIC of the three models in KEPT, relative to the best of the three, for
    every parcellation of ORDER that has a T2_model_comparison.csv. The values are also written as csv and returned."""
    names = [n for n in ORDER if os.path.exists(f'{RESDIR}/{n}/tables/T2_model_comparison.csv')]
    Q = pd.DataFrame({n: pd.read_csv(f'{RESDIR}/{n}/tables/T2_model_comparison.csv').set_index('model')['QAIC'] for n in names}).T
    D = Q[KEPT].sub(Q[KEPT].min(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(180 * MM, 62 * MM))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.36)
    x = np.arange(len(D)); w = 0.26
    for k, m in enumerate(KEPT):
        ax.bar(x + (k - 1) * w, D[m], w, color=STYLE[m][1], label=STYLE[m][0])
        for xi, v in zip(x, D[m]):
            if v < 1e-9:   # best model of this parcellation: no bar, so mark it
                ax.text(xi + (k - 1) * w, 0.1, '0', ha='center', va='bottom', fontsize=6, color=STYLE[m][1], fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels([NICE[n] for n in D.index], rotation=35, ha='right')
    ax.set_ylabel('ΔQAIC (0 = best of the three)')
    ax.legend(loc='upper left', ncol=3, bbox_to_anchor=(0, 1.13), borderaxespad=0)
    save(fig, 'supp_cge_models_qaic_three_models')
    D.round(3).to_csv(f'{OUT}/supp_cge_models_qaic_three_models_values.csv')
    return D


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    dd, cc, fits, T2 = data()
    print(f'{len(dd)} pairs; exp3 lambda = {fits["exp3"]["theta"]:.3f} mm')
    fig_S6(dd, cc, fits, T2)
    fig_panel(dd, cc, fits)
    print(fig_qaic().round(2))

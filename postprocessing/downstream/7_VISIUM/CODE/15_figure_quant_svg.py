"""Supplementary figure: gene specificity and cross-animal reproducibility of the Visium-ISH concordance (AuA1).

usage: python 15_figure_quant_svg.py [--reg similarity]        (run 13 and 14 first)
       visium_aua1_pipeline.ipynb runs it (Step 5) for both registrations.

Inputs (outputs/aua1/): gene_specificity_<patch>_<reg>.csv (13_gene_specificity.py); cross_animal_figure_genes_<reg>.csv,
cross_animal_gene_rho_<reg>.csv and cross_animal_visium_visium_<reg>.csv (14_cross_animal.py).

Panels (labels only on the figure; the explanation is in the caption):
  a  Figure 5 marker genes: same-gene rho in animal 724 (3922) and animal 725 (3851).
  b  All informative genes: percentile of the same-gene rho among the rho values with other genes' ISH maps,
     one step histogram per animal (50 = no better than an unrelated gene).
  c  Per-gene rho in animal 724 vs animal 725 (genes informative in both); Figure 5 genes in black (named in a).
  d  On the spots where the two patches overlap in BMCR: rho between the two animals' Visium data (Visium-Visium)
     and between each animal's Visium data and ISH (Visium-ISH), all informative genes.
Print specs: 180 mm wide; Arial 6-8 pt (laid out with metric-compatible Liberation Sans, font name rewritten to
Arial); text kept as editable <text>; line widths 0.5-1.5 pt. Colours: animal 724 blue #2a78d6, animal 725 orange
#eb6834 (distinguishable under colour-vision deficiency); between-animal values gray.
Outputs: figures/aua1/fig_supp_concordance_controls_<reg>.svg (+ .png preview)
"""
import argparse, re, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import vq_aua1 as va

ap = argparse.ArgumentParser(); ap.add_argument('--reg', default='similarity'); args = ap.parse_args()
MM = 1 / 25.4
plt.rcParams.update({
    'svg.fonttype': 'none', 'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial'],
    'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'legend.fontsize': 6, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2, 'ytick.major.size': 2, 'lines.linewidth': 1.0, 'patch.linewidth': 0.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
C724, C725, CVV, INK = '#2a78d6', '#eb6834', '#6b6b6b', '#2b2b2b'

# tables of 13 (S724, S725) and 14 (FG, GR, VV)
FG = pd.read_csv(f'{va.OUT_A}/cross_animal_figure_genes_{args.reg}.csv')
S724 = pd.read_csv(f'{va.OUT_A}/gene_specificity_3922_724_AuA1_{args.reg}.csv')
S725 = pd.read_csv(f'{va.OUT_A}/gene_specificity_3851_725_AuA1_{args.reg}.csv')
GR = pd.read_csv(f'{va.OUT_A}/cross_animal_gene_rho_{args.reg}.csv', index_col=0)
VV = pd.read_csv(f'{va.OUT_A}/cross_animal_visium_visium_{args.reg}.csv')

fig = plt.figure(figsize=(180 * MM, 110 * MM))
gs = fig.add_gridspec(2, 2, left=0.08, right=0.98, top=0.95, bottom=0.10, wspace=0.32, hspace=0.55)
ax = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]

# a: figure genes, both animals
a = ax[0]; x = np.arange(len(FG))
a.axhline(0, color=INK, lw=0.5)
a.scatter(x - 0.12, FG.rho_724, s=14, color=C724, lw=0, label='animal 724', zorder=3)
a.scatter(x + 0.12, FG.rho_725, s=14, color=C725, lw=0, label='animal 725', zorder=3)
a.set_xticks(x); a.set_xticklabels([g.lower() for g in FG.gene], style='italic')
a.set_ylabel('Spearman ρ (Visium vs ISH)'); a.set_ylim(-0.05, 0.65); a.legend(loc='upper left', handletextpad=0.2)

# b: percentile of same-gene rho among other genes, all informative genes
a = ax[1]; bins = np.arange(0, 101, 10)
for S, c, lab in ((S724, C724, 'animal 724'), (S725, C725, 'animal 725')):
    a.hist(S.percentile, bins=bins, histtype='step', color=c, lw=1.0, label=f'{lab} (n = {len(S)})')
a.axvline(50, color=INK, lw=0.5, ls=(0, (3, 2)))
a.set_xlabel('Percentile of same-gene ρ among other genes'); a.set_ylabel('Genes'); a.set_xlim(0, 100)
a.legend(loc='upper left', handletextpad=0.4)

# c: per-gene rho, animal 724 vs 725
a = ax[2]; lim = (-0.3, 0.8)
a.plot(lim, lim, color=INK, lw=0.5, ls=(0, (3, 2)))
a.scatter(GR.rho_724, GR.rho_725, s=6, color=CVV, lw=0, alpha=0.7)
fg_ids = dict(va.FIG_GENES).values(); F = GR.loc[GR.index.isin(fg_ids)]
a.scatter(F.rho_724, F.rho_725, s=12, color=INK, lw=0, zorder=3)
a.set_xlim(*lim); a.set_ylim(*lim); a.set_aspect('equal')
a.set_xlabel('ρ, animal 724'); a.set_ylabel('ρ, animal 725')

# d: Visium-Visium vs Visium-ISH on overlapping spots
a = ax[3]
data = [VV.rho_visium_visium, VV.rho_visium724_ish, VV.rho_visium725_ish]
cols = [CVV, C724, C725]
bp = a.boxplot(data, positions=[0, 1, 2], widths=0.45, showfliers=False, patch_artist=True,
               medianprops=dict(color=INK, lw=1.0), whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5),
               boxprops=dict(lw=0.5))
for p, c in zip(bp['boxes'], cols):
    p.set_facecolor(c); p.set_alpha(0.35); p.set_edgecolor(c)
rng = np.random.default_rng(0)
for i, (d, c) in enumerate(zip(data, cols)):
    a.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=3, color=c, lw=0, alpha=0.6, zorder=3)
a.axhline(0, color=INK, lw=0.5)
a.set_xticks([0, 1, 2]); a.set_xticklabels(['Visium 724\nvs Visium 725', 'Visium 724\nvs ISH', 'Visium 725\nvs ISH'])
a.set_ylabel('Spearman ρ')

for a, letter in zip(ax, 'abcd'):
    a.text(-0.16, 1.06, letter, transform=a.transAxes, fontsize=8, weight='bold', va='bottom')
# save; the font name in the SVG is rewritten to Arial
out = f'{va.FIG_A}/fig_supp_concordance_controls_{args.reg}'
fig.savefig(out + '.svg'); fig.savefig(out + '.png', dpi=300)
s = open(out + '.svg').read()
s = re.sub(r"'?Liberation Sans'?", "Arial", s); open(out + '.svg', 'w').write(s)
sizes = sorted(set(re.findall(r'font-size: ([\d.]+)px', s))); sw = sorted(set(re.findall(r'stroke-width: ([\d.]+)', s)))
print(f'{out}.svg: text elements {s.count("<text")}, font sizes {sizes} pt, stroke widths {sw} pt')

"""Direct comparison of neonatal (P0) and 1Y bulk RNA-seq regional profiles.

Uses the same steps as the NGS-vs-ISH notebook, applied to two RNA-seq datasets:
  regional mean of the per-region samples (P0: 4, 1Y: 3) -> average L/R cortical pairs
  -> 10 regions (R1_L1..R7_L7, TH, MB, CEC) -> divide each gene by its own max across 10 regions.
Then:
  panel-b style: region x region Pearson matrices across genes, one per age;
  panel-c style: correlation of the 45 distinct region-pair values between ages;
  per gene: Pearson/Spearman across the 10 regions between ages.
Gene sets: (1) the 221 ISH genes from the main analysis; (2) sensitivity: all genes with
regional mean >= 1 in at least one region in both ages (unique gene names only).
Gene-panel bootstrap (B=2000) resamples genes; it is conditional on these samples,
not a biological-replicate CI.
Inputs: the two RNA-seq tables of the data release, rnaseq/170407_CM_P0_samples_genefix.csv and
rnaseq/170407_CM_1Y_2026_genefix.csv (folder of the release: environment variable ATLAS_DATA), and the gene list
tables/gene_manifest.csv of the NGS-vs-ISH run named in MANIFEST (run ../NGS_vs_ISH_bestQC.ipynb first).
Output: analysis_2026-11-18_ngs_crym_tracer/runs/P0_vs_1Y_RNAseq (refuses to overwrite), with
  tables/P0_vs_1Y_summary.csv and tables/per_gene_P0_vs_1Y_<gene set>.csv,
  data/region_corr_<age>_<gene set>.csv and data/RNAseq_<age>_10region_means_ISH221.csv,
  figures/P0_vs_1Y_RNAseq.png and .svg, and results.json.
The combined figure of ../NGS_vs_ISH_bestQC.ipynb reads tables/P0_vs_1Y_summary.csv.
Run: python compare_P0_vs_1Y_RNAseq.py (no arguments).
"""
from pathlib import Path
import json
import os
import hashlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
NGS = HERE.parents[1]
DOWN = NGS.parent
BASE = DOWN / 'analysis_2026-11-18_ngs_crym_tracer'
OUT = BASE / 'runs/P0_vs_1Y_RNAseq'
MANIFEST = BASE / 'runs/adult_1Y_bestQC/ngs/tables/gene_manifest.csv'
ATLAS_DATA = Path(os.environ.get('ATLAS_DATA', '/path/to/MarmosetGeneAtlas_1Y'))  # folder of the data release
# age -> (CSV, sample labels); the sample columns are named <region>-<label>
SOURCES = {'P0': (ATLAS_DATA / 'rnaseq/170407_CM_P0_samples_genefix.csv', ('s1', 's2', 's3', 's4')),
           '1Y': (ATLAS_DATA / 'rnaseq/170407_CM_1Y_2026_genefix.csv', ('8F', '9F', '10F'))}
# the 17 sampled regions, and the ten regions after averaging the left and right cortical regions
SAMPLED = [f'{s}{i}' for s in ('L', 'R') for i in range(1, 8)] + ['MB', 'TH', 'CEC']
REGIONS = ['R1_L1', 'R2_L2', 'R3_L3', 'R4_L4', 'R5_L5', 'R6_L6', 'R7_L7', 'TH', 'MB', 'CEC']
SEED, BOOT = 20261126, 2000
IL = np.tril_indices(10, -1)  # the 45 distinct region pairs
STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['Arimo', 'Arial', 'Liberation Sans', 'DejaVu Sans'],
         'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
         'legend.fontsize': 6, 'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False,
         'axes.linewidth': .6}


def regional_means(path, labels):
    """Read one RNA-seq CSV and return the regional means, genes x 10 regions (columns REGIONS).

    labels: sample labels of the columns <region>-<label>. Gene names that occur on more than one row
    are dropped. The samples of each sampled region are averaged, then each left/right cortical pair.
    """
    cols = [f'{r}-{l}' for r in SAMPLED for l in labels]
    df = pd.read_csv(path, usecols=['gene_short_name', *cols], low_memory=False)
    df = df[~df.gene_short_name.duplicated(keep=False)].set_index('gene_short_name')
    x = df[cols].astype(float)
    assert np.isfinite(x.to_numpy()).all() and (x.to_numpy() >= 0).all()
    m = pd.DataFrame({r: x[[f'{r}-{l}' for l in labels]].mean(axis=1) for r in SAMPLED})
    ten = pd.DataFrame({f'R{i}_L{i}': (m[f'L{i}'] + m[f'R{i}']) / 2 for i in range(1, 8)})
    for r in ('TH', 'MB', 'CEC'):
        ten[r] = m[r]
    return ten[REGIONS]


def norm_rows(x):
    """Divide each gene row by its maximum over the regions."""
    return x / x.max(axis=1, keepdims=True)


def network(x):
    """Region x region Pearson correlation across genes (x: genes x regions)."""
    return np.corrcoef(x.T)


def compare(a, b, rng):
    """Compare two normalized matrices (genes x 10 regions) of the same genes.

    Returns the two region x region matrices, the summary (correlation of the 45 region-pair values,
    its 2.5-97.5 percentile range over BOOT resamples of the genes, medians of the per-gene
    correlations, Frobenius norm of the difference), and the per-gene Pearson and Spearman correlations.
    """
    ca, cb = network(a), network(b)
    r = float(np.corrcoef(ca[IL], cb[IL])[0, 1])
    boots = []
    for _ in range(BOOT):
        ix = rng.integers(0, len(a), len(a))
        boots.append(np.corrcoef(network(a[ix])[IL], network(b[ix])[IL])[0, 1])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    pg_p = np.array([np.corrcoef(a[i], b[i])[0, 1] for i in range(len(a))])
    pg_s = np.array([spearmanr(a[i], b[i]).statistic for i in range(len(a))])
    return ca, cb, dict(network_r=r, boot_ci_lo=lo, boot_ci_hi=hi, B=BOOT,
                        per_gene_pearson_median=float(np.nanmedian(pg_p)),
                        per_gene_spearman_median=float(np.nanmedian(pg_s)),
                        frobenius_difference=float(np.linalg.norm(ca - cb))), pg_p, pg_s


def main():
    """Compare the two ages for both gene sets and write tables, matrices, the figure and results.json."""
    OUT.mkdir(parents=True, exist_ok=False)
    for d in ('tables', 'figures', 'data'):
        (OUT / d).mkdir()
    # Regional means per age, and the two gene sets.
    raw = {k: regional_means(*v) for k, v in SOURCES.items()}
    ish_genes = pd.read_csv(MANIFEST).gene.tolist()
    both = raw['P0'].index.intersection(raw['1Y'].index)
    expressed = [g for g in both if raw['P0'].loc[g].max() >= 1 and raw['1Y'].loc[g].max() >= 1]
    sets = {'ISH_221_genes': ish_genes, 'expressed_both_ages_ge1': expressed}
    rng = np.random.default_rng(SEED)
    rows, figs = [], {}
    # Statistics and tables per gene set.
    for name, genes in sets.items():
        a = norm_rows(raw['P0'].loc[genes].to_numpy())
        b = norm_rows(raw['1Y'].loc[genes].to_numpy())
        assert np.isfinite(a).all() and np.isfinite(b).all()
        ca, cb, stats, pg_p, pg_s = compare(a, b, rng)
        rows.append(dict(gene_set=name, n_genes=len(genes), **stats))
        pd.DataFrame(dict(gene=genes, pearson_r=pg_p, spearman_r=pg_s)).to_csv(OUT / f'tables/per_gene_P0_vs_1Y_{name}.csv', index=False)
        pd.DataFrame(ca, index=REGIONS, columns=REGIONS).to_csv(OUT / f'data/region_corr_P0_{name}.csv')
        pd.DataFrame(cb, index=REGIONS, columns=REGIONS).to_csv(OUT / f'data/region_corr_1Y_{name}.csv')
        figs[name] = (ca, cb, stats, pg_p)
    for k, v in raw.items():
        v.loc[ish_genes].to_csv(OUT / f'data/RNAseq_{k}_10region_means_ISH221.csv')
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'tables/P0_vs_1Y_summary.csv', index=False)
    print(table.to_string())

    # Figure, one row per gene set: the two matrices, the 45 region pairs, the per-gene correlations.
    with matplotlib.rc_context(STYLE):
        mm = 1 / 25.4
        fig, axes = plt.subplots(2, 4, figsize=(180 * mm, 85 * mm), gridspec_kw=dict(width_ratios=[1, 1, 1, 1]))
        for row, (name, (ca, cb, stats, pg)) in enumerate(figs.items()):
            for j, (c, t) in enumerate([(ca, 'P0 RNA-seq'), (cb, '1Y RNA-seq')]):
                ax = axes[row, j]
                im = ax.imshow(c, vmin=-1, vmax=1, cmap='jet', interpolation='nearest')
                ax.set_xticks(range(10), REGIONS, rotation=90)
                ax.set_yticks(range(10), REGIONS)
                ax.set_title(f'{t}\n{name} (n={len(pg)})')
            fig.colorbar(im, ax=axes[row, 1], shrink=.8, ticks=[-1, 0, 1])
            ax = axes[row, 2]
            ax.scatter(ca[IL], cb[IL], s=6, c='k', lw=0)
            ax.plot([-1, 1], [-1, 1], ':', c='grey', lw=.6)
            ax.set(xlim=(-1, 1), ylim=(-1, 1), xlabel='P0 region-pair r', ylabel='1Y region-pair r',
                   title=f"r = {stats['network_r']:.3f} [{stats['boot_ci_lo']:.3f}–{stats['boot_ci_hi']:.3f}]")
            ax.set_aspect('equal')
            ax = axes[row, 3]
            ax.hist(pg[np.isfinite(pg)], bins=np.linspace(-1, 1, 25), color='grey')
            ax.axvline(np.nanmedian(pg), c='k', lw=.8)
            ax.set(xlabel='Per-gene r (P0 vs 1Y, 10 regions)', ylabel='Genes',
                   title=f'median {np.nanmedian(pg):.3f}')
        fig.tight_layout()
        for ext in ('png', 'svg'):
            fig.savefig(OUT / f'figures/P0_vs_1Y_RNAseq.{ext}', dpi=300, bbox_inches='tight')
        plt.close(fig)
    with open(OUT / 'results.json', 'x') as f:
        json.dump(dict(summary=rows, seed=SEED,
                       sources={k: dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for k, (p, _) in SOURCES.items()},
                       note='Gene-panel bootstrap is conditional on these samples; not a biological-replicate CI.'),
                  f, indent=2, default=float)


if __name__ == '__main__':
    main()

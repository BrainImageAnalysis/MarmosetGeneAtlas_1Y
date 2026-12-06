"""Gene-specificity control: does each Visium gene agree better with the ISH map of the SAME gene than with the ISH
maps of other genes? (No random placements; the registration is fixed.)

usage: python 13_gene_specificity.py            (AuA1 patches 3922 and 3851; similarity and affine registrations)
       visium_aua1_pipeline.ipynb runs it (Step 3).

Inputs (read through vq_aua1): outputs/bmcr/<patch>/spots_bmcr_<reg>.csv from 10_tobmcr_quick.py, the Visium count
matrices of the two patches and the bmcr_map of every ISH stack.

For each patch and registration:
  1. Visium: log-normalised expression, smoothed over spots (sigma 100 um), for every gene that has an ISH stack.
  2. ISH: every bmcr_map read at the spots' BMCR positions (cached by vq_aua1.build_ish_cache).
  3. Spearman rho between each informative Visium gene and every informative ISH map (Visium gene x ISH map matrix).
  4. For each Visium gene: rho with its own ISH stack ('same gene') and its percentile among the rho values with all
     ISH maps of OTHER genes (other stacks of the same gene are excluded from the comparison set).
     Percentile 50 = no better than an unrelated gene; 100 = better than every other gene.
Summary per patch/registration: median same-gene rho, median other-gene rho, Mann-Whitney test (same > other),
median percentile, fraction of genes above the 50th / 90th percentile.
Outputs (outputs/aua1/): gene_specificity_<patch>_<reg>.csv (one row per same-gene pair),
                         gene_specificity_summary.csv, rho_matrix_<patch>_<reg>.csv.gz (Visium gene x ISH map),
                         ish_at_spots_<patch>_<reg>.npz (the ISH values of item 2, cached)
"""
import warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
import vq_aua1 as va

va.build_ish_cache()
summary = []
for patch, animal in va.PATCHES.items():
    ad, W = va.visium(patch)
    for reg in va.REGS:
        Y = va.ish_at_spots(patch, reg, ad.obs_names)
        ok = np.isfinite(Y.to_numpy()).all(1)                       # spots inside the BMCR volume for every map
        G = va.gene_table(ad, Y)
        info = G[G.informative]
        ish_info = [c for c in Y.columns if va.ish_informative(Y[c].to_numpy())]
        # Visium (smoothed) for the informative genes; one column per ISH stack row (genes can repeat)
        vg = info.drop_duplicates('visium_gene').visium_gene.tolist()
        Xs = np.column_stack([W @ ad[:, g].X.toarray().ravel() for g in vg])
        Rv = va.rank_matrix(Xs[ok]); Ri = va.rank_matrix(Y[ish_info].to_numpy()[ok])
        RHO = pd.DataFrame(Rv.T @ Ri / ok.sum(), index=vg, columns=ish_info)      # Spearman rho matrix
        RHO.to_csv(f'{va.OUT_A}/rho_matrix_{patch}_{reg}.csv.gz')
        # same-gene rho and its percentile among the ISH maps of other genes (gene symbol = stack name before '_1Y_')
        sym_of = {c: c.split('_1Y_')[0].upper() for c in ish_info}
        rows = []
        for r in info.itertuples():
            rr = RHO.loc[r.visium_gene]
            same = rr[r.ish_id]
            other = rr[[c for c in ish_info if sym_of[c] != r.gene]].dropna()
            rows.append(dict(ish_id=r.ish_id, gene=r.gene, figure_gene=r.ish_id in dict(va.FIG_GENES).values(),
                             rho_same=same, rho_other_median=other.median(), n_other=len(other),
                             percentile=float((other < same).mean() * 100)))
        S = pd.DataFrame(rows).sort_values('percentile', ascending=False)
        S.to_csv(f'{va.OUT_A}/gene_specificity_{patch}_{reg}.csv', index=False)
        # summary of this patch and registration
        other_all = np.concatenate([RHO.loc[g, [c for c in ish_info if sym_of[c] != g.upper()]].dropna().to_numpy()
                                    for g in vg])
        summary.append(dict(patch=patch, animal=animal, registration=reg, n_spots=int(ok.sum()),
                            n_genes_shared=len(G), n_informative=len(S), n_ish_maps_compared=len(ish_info),
                            median_rho_same=S.rho_same.median(), median_rho_other=np.median(other_all),
                            mwu_p_same_gt_other=mannwhitneyu(S.rho_same, other_all, alternative='greater').pvalue,
                            median_percentile=S.percentile.median(),
                            frac_above_50th=(S.percentile > 50).mean(), frac_above_90th=(S.percentile >= 90).mean(),
                            figure_genes_percentiles='; '.join(f'{x.gene} {x.percentile:.0f}' for x in
                                                               S[S.figure_gene].itertuples())))
        print(f'{patch} {reg}: {len(S)} informative genes; same {S.rho_same.median():.2f} vs other '
              f'{np.median(other_all):.2f}; median percentile {S.percentile.median():.0f}', flush=True)
pd.set_option('display.width', 250)
SUM = pd.DataFrame(summary); SUM.to_csv(f'{va.OUT_A}/gene_specificity_summary.csv', index=False)
print(SUM.drop(columns='figure_genes_percentiles').round(3).to_string(index=False))
print(SUM[['patch', 'registration', 'figure_genes_percentiles']].to_string(index=False))

"""Cross-animal reproducibility of the Visium-ISH concordance (AuA1: 3922 = animal 724, 3851 = animal 725).

usage: python 14_cross_animal.py            (run 13_gene_specificity.py first)
       visium_aua1_pipeline.ipynb runs it (Step 4).

Inputs: outputs/aua1/gene_specificity_<patch>_<reg>.csv, rho_matrix_<patch>_<reg>.csv.gz and the ISH cache
ish_at_spots_<patch>_<reg>.npz (13_gene_specificity.py), outputs/bmcr/<patch>/spots_bmcr_<reg>.csv (10_tobmcr_quick.py)
and the Visium count matrices of the two patches (read through vq_aua1).

Three questions, answered for each registration (similarity = main text, affine = supplementary):
  A. Figure genes: the seven Figure 5 marker genes - rho (Visium vs ISH, same gene) in each animal.
  B. Gene-level reproducibility: for genes informative in both patches, are the genes that agree well with ISH in
     animal 724 the same ones that agree well in animal 725? Spearman correlation of per-gene rho across animals.
  C. Benchmark from Visium itself: both patches land on the same BMCR coronal section and overlap. At each 3922 spot,
     the 3851 expression is interpolated from 3851 spots nearby in BMCR (Gaussian weights, sigma = 1 voxel = 0.1 mm,
     within 0.3 mm; spots with < 3 neighbours are left out). Per gene, on the same overlapping spots:
        rho_VV  = Visium (724) vs Visium (725)     -> agreement between two animals with the same technology
        rho_VI  = Visium (724) vs ISH, and Visium (725, interpolated) vs ISH
     If rho_VI is close to rho_VV, Visium-ISH agreement is as high as agreement between two animals allows.
     The 3851 values are interpolated from unsmoothed expression (the Gaussian interpolation is the smoothing), the
     3922 values are smoothed over spots (sigma 100 um) as everywhere else.
Outputs (outputs/aua1/): cross_animal_figure_genes_<reg>.csv, cross_animal_gene_rho_<reg>.csv,
                         cross_animal_visium_visium_<reg>.csv, cross_animal_summary.csv
"""
import warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, wilcoxon
import vq_aua1 as va

A_PATCH, B_PATCH = '3922_724_AuA1', '3851_725_AuA1'
adA, WA = va.visium(A_PATCH); adB, WB = va.visium(B_PATCH)
summary = []
for reg in va.REGS:
    # ---------- A + B: per-gene same-gene rho from 13
    SA = pd.read_csv(f'{va.OUT_A}/gene_specificity_{A_PATCH}_{reg}.csv').set_index('ish_id')
    SB = pd.read_csv(f'{va.OUT_A}/gene_specificity_{B_PATCH}_{reg}.csv').set_index('ish_id')
    both = SA.index.intersection(SB.index)
    GR = pd.DataFrame({'gene': SA.loc[both, 'gene'], 'rho_724': SA.loc[both, 'rho_same'],
                       'rho_725': SB.loc[both, 'rho_same'], 'pct_724': SA.loc[both, 'percentile'],
                       'pct_725': SB.loc[both, 'percentile']})
    GR.to_csv(f'{va.OUT_A}/cross_animal_gene_rho_{reg}.csv')
    r_genes, p_genes = spearmanr(GR.rho_724, GR.rho_725)
    # figure genes: rho from the rho matrices (defined even if a gene is not 'informative' in one patch)
    fg = []
    for g, sid in va.FIG_GENES:
        row = dict(gene=g, ish_id=sid)
        for patch, an in va.PATCHES.items():
            M = pd.read_csv(f'{va.OUT_A}/rho_matrix_{patch}_{reg}.csv.gz', index_col=0)
            S = pd.read_csv(f'{va.OUT_A}/gene_specificity_{patch}_{reg}.csv').set_index('ish_id')
            row[f'rho_{an}'] = M.loc[g, sid] if (g in M.index and sid in M.columns) else np.nan
            row[f'percentile_{an}'] = S.loc[sid, 'percentile'] if sid in S.index else np.nan
        fg.append(row)
    FG = pd.DataFrame(fg); FG.to_csv(f'{va.OUT_A}/cross_animal_figure_genes_{reg}.csv', index=False)

    # ---------- C: Visium vs Visium across animals on overlapping spots
    # spot positions in the coronal plane (BMCR x, z in voxels; 1 voxel = 0.1 mm)
    PA = va.spots_bmcr(A_PATCH, reg).loc[adA.obs_names][['bmcr_x', 'bmcr_z']].to_numpy()
    PB = va.spots_bmcr(B_PATCH, reg).loc[adB.obs_names][['bmcr_x', 'bmcr_z']].to_numpy()
    nb = cKDTree(PB).query_ball_point(PA, r=3.0)                        # 3851 spots within 0.3 mm of each 3922 spot
    keep = np.array([len(x) >= 3 for x in nb])
    rows_i, cols_i, wts = [], [], []
    for i in np.where(keep)[0]:
        j = np.array(nb[i]); w = np.exp(-((PB[j] - PA[i]) ** 2).sum(1) / 2.0)   # sigma = 1 voxel
        rows_i += [i] * len(j); cols_i += list(j); wts += list(w / w.sum())
    from scipy import sparse
    T = sparse.csr_matrix((wts, (rows_i, cols_i)), shape=(len(PA), len(PB)))      # 3851 -> 3922 interpolation
    YA = va.ish_at_spots(A_PATCH, reg, adA.obs_names)
    okA = keep & np.isfinite(YA.to_numpy()).all(1)
    genes = sorted(set(GR.gene))                                                   # informative in both patches
    visA = {g.upper(): g for g in adA.var_names}; visB = {g.upper(): g for g in adB.var_names}
    vv = []
    for sid in GR.index:
        g = GR.loc[sid, 'gene']
        xa = WA @ adA[:, visA[g]].X.toarray().ravel()                                 # 3922, smoothed
        xb = T @ adB[:, visB[g]].X.toarray().ravel()                                  # 3851, interpolated at 3922 spots
        y = YA[sid].to_numpy()
        m = okA
        vv.append(dict(ish_id=sid, gene=g, figure_gene=sid in dict(va.FIG_GENES).values(),
                       rho_visium_visium=spearmanr(xa[m], xb[m])[0],
                       rho_visium724_ish=spearmanr(xa[m], y[m])[0], rho_visium725_ish=spearmanr(xb[m], y[m])[0]))
    VV = pd.DataFrame(vv); VV.to_csv(f'{va.OUT_A}/cross_animal_visium_visium_{reg}.csv', index=False)
    VV['rho_visium_ish_mean'] = VV[['rho_visium724_ish', 'rho_visium725_ish']].mean(1)
    summary.append(dict(registration=reg, n_genes_informative_both=len(GR),
                        spearman_rho724_vs_rho725=r_genes, p=p_genes,
                        figure_genes_rho_724=', '.join(f'{r.gene} {r.rho_724:.2f}' for r in FG.itertuples()),
                        figure_genes_rho_725=', '.join(f'{r.gene} {r.rho_725:.2f}' for r in FG.itertuples()),
                        n_overlap_spots=int(okA.sum()), frac_3922_spots_overlapping=float(okA.mean()),
                        median_rho_visium_visium=VV.rho_visium_visium.median(),
                        median_rho_visium724_ish=VV.rho_visium724_ish.median(),
                        median_rho_visium725_ish=VV.rho_visium725_ish.median(),
                        wilcoxon_p_VV_vs_VImean=wilcoxon(VV.rho_visium_visium, VV.rho_visium_ish_mean).pvalue,
                        figure_genes_VV=', '.join(f'{r.gene} {r.rho_visium_visium:.2f}' for r in VV[VV.figure_gene].itertuples())))
    print(f'{reg}: {len(GR)} genes informative in both; per-gene rho 724 vs 725: Spearman {r_genes:.2f} (p={p_genes:.1e}); '
          f'overlap {okA.mean() * 100:.0f}% of 3922 spots; median rho VV {VV.rho_visium_visium.median():.2f}, '
          f'V724-ISH {VV.rho_visium724_ish.median():.2f}, V725-ISH {VV.rho_visium725_ish.median():.2f}', flush=True)
    print(FG.round(2).to_string(index=False))
    print(VV[VV.figure_gene].round(2).to_string(index=False))
pd.DataFrame(summary).to_csv(f'{va.OUT_A}/cross_animal_summary.csv', index=False)

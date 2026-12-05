"""Reproduce the Visium clustering of get_visium_clusters.ipynb (sample 3922 AuA1) and save labels + markers.

Same steps as the notebook: normalize_total -> log1p -> HVG (seurat, 2000) -> PCA (50) -> neighbors -> leiden (res 1).
Leiden labels are not reproducible across scanpy/igraph versions, so the 2025 labels cannot be recovered exactly.
A settings sweep (arpack/covariance_eigh x res 1.0-1.2) was run; covariance_eigh + res 1.1 gives 10 clusters like the
figure, with 6 of the 7 figure pairs keeping their number (c0 PRKCD, c1 CPLX3, c2 ETV1, c3 PVALB, c4 PDE10A, c6 CRYAB).
Downstream, clusters are matched to the figure by marker gene (the cluster where that gene is most enriched), so the
cluster-level metric does not depend on the label numbers. The main concordance measure is cluster-free.
Outputs: outputs/visium_spots.csv (barcode, coords, cluster), outputs/visium_markers.csv, figures/qc_clusters.png
"""
import numpy as np, pandas as pd, scanpy as sc
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import vq_common as v

ad = v.load_visium()
ad.layers['counts'] = ad.X.copy()
sc.pp.normalize_total(ad)
sc.pp.log1p(ad)
sc.pp.highly_variable_genes(ad, flavor='seurat', n_top_genes=2000)
sc.pp.pca(ad, n_comps=50, svd_solver='covariance_eigh', random_state=0)
sc.pp.neighbors(ad, random_state=0)
sc.tl.leiden(ad, key_added='clusters', flavor='leidenalg', n_iterations=-1, resolution=1.1, random_state=0)
print(ad.obs['clusters'].value_counts().sort_index().to_dict())
X = ad[:, [g for _, g in v.FIG_PAIRS]].X.toarray()
mean_by = pd.DataFrame(X, columns=[g for _, g in v.FIG_PAIRS]).groupby(ad.obs['clusters'].to_numpy()).mean()
print('mean log-expr of figure genes by cluster:'); print(mean_by.round(2))
match = {g: int(mean_by[g].idxmax()) for _, g in v.FIG_PAIRS}
pd.Series(match, name='matched_cluster').rename_axis('gene').to_csv(f'{v.OUT}/figure_gene_cluster_match.csv')
print('figure gene -> cluster with highest mean:', match)

sc.tl.rank_genes_groups(ad, 'clusters', method='t-test')
rg = ad.uns['rank_genes_groups']
rows = []
for g in ad.obs['clusters'].cat.categories:
    for r, (n, s, lfc, p) in enumerate(zip(rg['names'][g], rg['scores'][g], rg['logfoldchanges'][g], rg['pvals_adj'][g])):
        rows.append(dict(cluster=int(g), rank=r + 1, gene=n, score=s, logfc=lfc, padj=p))
mk = pd.DataFrame(rows)
mk[mk['rank'] <= 300].to_csv(f'{v.OUT}/visium_markers.csv', index=False)

for c, g in v.FIG_PAIRS:
    r = mk[(mk.cluster == c) & (mk.gene == g)]
    print(f'cluster {c} {g}: rank {int(r["rank"].iloc[0]) if len(r) else "NA"}  logFC {r["logfc"].iloc[0]:.2f}' if len(r) else f'{c} {g} NA')

df = ad.obs[['in_tissue', 'array_row', 'array_col', 'pxl_row', 'pxl_col', 'clusters']].copy()
df['total_counts'] = np.asarray(ad.layers['counts'].sum(1)).ravel()
df.to_csv(f'{v.OUT}/visium_spots.csv')
ad.write_h5ad(f'{v.OUT}/visium_3922_processed.h5ad')

fig, ax = plt.subplots(figsize=(7, 7))
for c in ad.obs['clusters'].cat.categories:
    m = (ad.obs['clusters'] == c).to_numpy()
    ax.scatter(df.pxl_col[m], df.pxl_row[m], s=6, label=c)
ax.invert_yaxis(); ax.set_aspect('equal'); ax.legend(markerscale=3); ax.set_title('Reproduced leiden clusters')
plt.savefig(f'{v.FIG}/qc_clusters.png', dpi=100, bbox_inches='tight')

"""QC montage: maximum-intensity projections (3 axes) of bmcr_map for each duplicate gene pair."""
import os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import duplicate_gene_consistency as base
OUT = os.path.join(os.path.dirname(base.OUT_DEFAULT), 'qc')
pairs = pd.read_csv(os.path.join(base.OUT_DEFAULT, 'duplicate_gene_pairs.csv'), dtype=str)
fig, ax = plt.subplots(len(pairs), 6, figsize=(15, 2.6 * len(pairs)))
for i, p in pairs.iterrows():
    for j, f in enumerate([p.map_a, p.map_b]):
        v = base.load_map(f).astype(np.float32) / 255
        for k, axis in enumerate([2, 0, 1]):   # axial-ish, sagittal-ish, coronal-ish (array axes)
            a = ax[i, j * 3 + k]
            a.imshow(np.rot90(v.max(axis)), cmap='magma', vmin=0, vmax=1)
            a.set_xticks([]); a.set_yticks([])
            if k == 0:
                a.set_title(f'{f}  n(p≥.5)={(v>=.5).sum():,}', fontsize=8, loc='left')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'mip_duplicate_pairs.png'), dpi=110)
print('saved')

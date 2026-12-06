"""Builds duplicate_gene_consistency.ipynb (plain json, no nbformat needed). Re-run after editing cells here.

The text of every notebook cell is a string in this file: md(...) adds a markdown cell, code(...) a code cell, in
the order of the calls. The notebook is the notebook version of duplicate_gene_consistency.py and
volume_matched_metrics.py (see its first cell).

Input:  none (the paths that the notebook reads are set in its "1. Config" cell).
Output: duplicate_gene_consistency.ipynb next to this script (an existing file is replaced; cells have no outputs).
Run:    python make_notebook.py
"""
import json, os

# cells of the notebook, in order; md() appends a markdown cell and code() a code cell (leading and trailing newlines
# of the text are removed)
cells = []
def md(s):   cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
def code(s): cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

# ---- title cell
md(r'''
# Inter-individual consistency: same gene in two marmosets (3D `bmcr_map`)

Notebook version of `duplicate_gene_consistency.py` + `volume_matched_metrics.py`, for troubleshooting.
Built by `make_notebook.py` (edit there and re-run, or edit this notebook directly; they are not linked).

**Sections**
1. Config: paths (auto-detected for the sshfs mount or the server), thresholds, coarse regions
2. Load data: duplicate pairs, brain domain, atlas regions, maps
3. Metric functions
4. **Troubleshoot one pair**: value histograms, expression volume, threshold sweep, MIPs, slice overlays, per-region table
5. Threshold sweep for all 9 pairs
6. Full run (all comparisons incl. null and L/R; ~30 min), or load the CSVs the scripts already wrote
7. Summaries

All measures are 3D on the 0.1 mm BMCR grid and use `bmcr_map` (segmentation probability), never `bmcr_img`.

**Note on thresholds:** the saved maps have no values between 0 and ~0.38 (0.25 for CDH8_329): lower
probabilities were already zeroed. Any threshold ≤ 0.3 therefore means "any non-zero voxel".
''')

# ---- 1. Config: imports, paths, thresholds, coarse regions
md('## 1. Config')
code(r'''
import os, re, time, json
from collections import defaultdict
from itertools import product
import numpy as np, pandas as pd, nibabel as nib
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)

def first_existing(*paths):
    for p in paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(paths)

# sshfs mount first, then the server paths -- edit if your layout differs
PROJ = first_existing('/home/username/projects_mnt/shimogori_adult', '/home/username/shimogori/shimogori_adult')
PROCESSED = first_existing('/home/username/projects_mnt/PROCESSED', '/disk/charissa/PROCESSED')

GENE_ROOT  = f'{PROCESSED}/by_gene_all_reallinks'
BRAIN_MASK = f'{PROCESSED}/gene_avg_sym_2024_resliced_mask2.nii.gz'
ATLAS      = f'{PROJ}/postprocessing/downstream/DATA/resliced_2024/STPT_population_average-atlas_segmentation_resliced2024.nii.gz'
OUT        = f'{PROJ}/evaluation/interindividual_consistency/outputs'
OUT_NB     = f'{PROJ}/evaluation/interindividual_consistency/outputs_notebook'   # notebook writes here, never over the script outputs
os.makedirs(OUT_NB, exist_ok=True)

VOX_MM     = 0.1
THRESHOLDS = (0.3, 0.5, 0.7)     # Dice / distance thresholds on probability
MIN_VOX    = 20                  # region counts as "expressed" with >= 20 voxels (0.02 mm^3) at p >= 0.5

# STPT labels (DATA/resliced_2024/0STPT_population_average-atlas_segmentation.txt), L/R merged
COARSE = {
    'Cortex (incl. claustrum)':     [1, 2, 21, 22],
    'Hippocampal formation':        [17, 18],
    'Amygdala':                     [15, 16],
    'Striatum (Cd, Pu, Acb)':       [5, 6, 7, 8, 9, 10],
    'Pallidum, septum, BNST':       [25, 26, 33, 34, 36],
    'Diencephalon (Thal, Hb, STh)': [3, 4, 27, 28, 31, 32],
    'Midbrain (SC/IC, PAG, SN)':    [11, 12, 13, 14, 29, 30],
    'Pons':                         [23, 24],
    'Cerebellum':                   [35],
    'Internal capsule':             [19, 20],
}
REGION_NAMES = list(COARSE) + ['Unlabelled (in brain mask)']
print(GENE_ROOT, ATLAS, OUT_NB, sep='\n')
''')

# ---- 2. Load data: duplicate pairs, map loader and brain domain, maps of the marmosets involved
md('## 2. Load data')
code(r'''
gene_of = lambda folder: folder.split('_1Y_')[0]
mid_of  = lambda folder: re.search(r'_1Y_(\d+)-', folder).group(1)

folders = sorted(f for f in os.listdir(GENE_ROOT) if '_1Y_' in f)
by_mid, by_gene = defaultdict(list), defaultdict(list)
for f in folders:
    by_mid[mid_of(f)].append(f); by_gene[gene_of(f)].append(f)
dups = {g: fs for g, fs in sorted(by_gene.items()) if len(fs) > 1}
pairs = pd.DataFrame([dict(gene=g, map_a=fs[0], map_b=fs[1], mid_a=mid_of(fs[0]), mid_b=mid_of(fs[1]))
                      for g, fs in dups.items()])
assert all(len(fs) == 2 for fs in dups.values()), 'a gene appears in >2 marmosets: extend the code'
pairs
''')
code(r'''
def load_map(folder):
    """bmcr_map as raw uint8 (probability*255). Raw values are used because the header slope is not
    always 1/255 (AMOTL1_1Y_329-9: 0.00337, TGFA/DCX: 1.0) although the stored data are 0..255."""
    im = nib.load(os.path.join(GENE_ROOT, folder, 'bmcr_map.nii.gz'))
    raw = np.asarray(im.dataobj.get_unscaled())
    if raw.dtype != np.uint8:   # NPY_1Y_369-2 is float32 (k/253)
        raw = np.round(np.asarray(im.get_fdata()) * 255).clip(0, 255).astype(np.uint8)
    return raw

# brain domain D = brain mask | atlas > 0; maps are kept as uint8 vectors over D
mask  = np.asarray(nib.load(BRAIN_MASK).dataobj) > 0
atlas = np.asarray(nib.load(ATLAS).dataobj).astype(np.int16)
SHAPE = mask.shape
DOM   = mask | (atlas > 0)
IDX   = np.flatnonzero(DOM)
COORDS = (np.argwhere(DOM) * VOX_MM).astype(np.float32)     # same order as IDX
reg_vol = np.full(SHAPE, len(REGION_NAMES) - 1, np.int8)
for r, labels in enumerate(COARSE.values()):
    reg_vol[np.isin(atlas, labels)] = r
REGION = reg_vol.ravel()[IDX]
print(f'domain {len(IDX):,} voxels = {len(IDX)*VOX_MM**3:,.0f} mm^3')
pd.Series({n: int((REGION == r).sum()) for r, n in enumerate(REGION_NAMES)}, name='voxels')
''')
code(r'''
# load every map of the marmosets involved (needed for the null); ~30 s over sshfs
t0 = time.time()
vec, info = {}, []
for m in sorted(set(pairs.mid_a) | set(pairs.mid_b)):
    for f in by_mid[m]:
        raw = load_map(f); v = raw.ravel()[IDX]; tot = int(raw.astype(np.int64).sum())
        nz = raw[raw > 0]
        info.append(dict(map=f, gene=gene_of(f), mid=m,
                         pct_brain_nonzero=100 * (v > 0).mean(), pct_brain_t50=100 * (v >= 128).mean(),
                         min_nonzero_p=nz.min() / 255 if nz.size else np.nan,
                         signal_outside_domain=1 - v.astype(np.int64).sum() / tot if tot else np.nan,
                         is_empty=tot == 0))
        if tot:
            vec[f] = v
info = pd.DataFrame(info)
print(f'{len(vec)} maps in {time.time()-t0:.0f}s; empty: {list(info["map"][info.is_empty])}')
info.round(3)
''')

# ---- 3. Metric functions: pair_metrics, volume-matched metrics, inputs of the L/R comparison
md('## 3. Metric functions')
code(r'''
def _sym_dist(ca, cb, tree_a, tree_b):
    """symmetric nearest-voxel distances (mm); one-sided if a set is empty"""
    parts = []
    if len(ca) and tree_b is not None: parts.append(('a', tree_b.query(ca)[0]))
    if len(cb) and tree_a is not None: parts.append(('b', tree_a.query(cb)[0]))
    if not parts:
        return dict(median=np.nan, mean=np.nan, p95=np.nan)
    both = np.concatenate([d for _, d in parts])
    return dict(median=float(np.median(both)), mean=float(both.mean()),
                p95=float(max(np.percentile(d, 95) for _, d in parts)))   # HD95 convention


def pair_metrics(a8, b8, coords=COORDS, region=REGION):
    """a8, b8: uint8 vectors over the same domain -> rows (whole brain + each region).
    soft_dice = 2*sum(min(a,b))/(sum a + sum b); dice_tXX on p >= t; distances at each t (mm);
    per region: Dice inside the region, distances from region voxels to the other map ANYWHERE."""
    a = a8.astype(np.float32) / 255.; b = b8.astype(np.float32) / 255.
    nz = np.flatnonzero((a8 > 0) | (b8 > 0))
    an, bn, rn, cn = a[nz], b[nz], region[nz], coords[nz]
    trees = {}
    for t in THRESHOLDS:
        ma, mb = an >= t, bn >= t
        trees[t] = (ma, mb, cKDTree(cn[ma]) if ma.any() else None, cKDTree(cn[mb]) if mb.any() else None)
    pear = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
    rows = []
    for r in [-1] + list(range(len(REGION_NAMES))):
        whole = r == -1
        sel = np.ones(len(nz), bool) if whole else (rn == r)
        sa, sb = an[sel], bn[sel]
        row = dict(region='Whole brain' if whole else REGION_NAMES[r],
                   n_a_t50=int((sa >= .5).sum()), n_b_t50=int((sb >= .5).sum()))
        row['expressed_both'] = row['n_a_t50'] >= MIN_VOX and row['n_b_t50'] >= MIN_VOX
        ok = whole or row['n_a_t50'] >= MIN_VOX or row['n_b_t50'] >= MIN_VOX
        den = sa.sum() + sb.sum()
        row['soft_dice'] = float(2 * np.minimum(sa, sb).sum() / den) if (ok and den > 0) else np.nan
        for t in THRESHOLDS:
            ma, mb, ta, tb = trees[t]; xa, xb = ma & sel, mb & sel; k = f't{int(t*100):02d}'
            d = xa.sum() + xb.sum()
            row[f'dice_{k}'] = float(2 * (xa & xb).sum() / d) if (ok and d > 0) else np.nan
            dd = _sym_dist(cn[xa], cn[xb], ta, tb) if (ok and ta is not None and tb is not None) \
                 else dict(median=np.nan, mean=np.nan, p95=np.nan)
            for s, v in dd.items():
                row[f'dist_{s}_{k}'] = v
        row['pearson'] = pear if whole else np.nan
        rows.append(row)
    return rows


def top_n_mask(v, n):
    """n highest-probability voxels. Only meaningful if n <= number of non-zero voxels
    (beyond that, zero-valued voxels would be picked arbitrarily)."""
    m = np.zeros(len(v), bool)
    if n > 0:
        m[np.argpartition(-v.astype(np.int16), n - 1)[:n]] = True
    return m


def vm_metrics(a8, b8, coords=COORDS, region=REGION):
    """volume-independent measures: vm_dice (each map cut to its top-N voxels, N = smaller volume at
    p >= 0.5) and directional distance from the sparser map's voxels to the denser map (mm)."""
    na, nb = int((a8 >= 128).sum()), int((b8 >= 128).sum()); n = min(na, nb)
    ma, mb = top_n_mask(a8, n), top_n_mask(b8, n)
    sparse, dense = (a8, b8) if na <= nb else (b8, a8)
    cs, cd = sparse >= 128, dense >= 128
    d = cKDTree(coords[cd]).query(coords[cs])[0] if (cs.any() and cd.any()) else np.array([])
    reg_s = region[cs]
    rows = []
    for r in [-1] + list(range(len(REGION_NAMES))):
        sel = np.ones(len(a8), bool) if r == -1 else (region == r)
        xa, xb = ma & sel, mb & sel; den = xa.sum() + xb.sum()
        dr = d if r == -1 else d[reg_s == r]
        ok = len(dr) >= MIN_VOX
        rows.append(dict(region='Whole brain' if r == -1 else REGION_NAMES[r], n_matched=n,
                         vol_ratio=max(na, nb) / max(1, n),
                         vm_dice=float(2 * (xa & xb).sum() / den) if den >= MIN_VOX else np.nan,
                         dir_median=float(np.median(dr)) if ok else np.nan,
                         dir_p95=float(np.percentile(dr, 95)) if ok else np.nan))
    return rows


def lr_inputs(v8):
    """left half vs mirrored right half of one map (flip along array axis 0)"""
    vol = np.zeros(SHAPE, np.uint8); vol.ravel()[IDX] = v8
    keep = (DOM | DOM[::-1]); keep[SHAPE[0] // 2:] = False
    sel = np.flatnonzero(keep.ravel())
    return (vol.ravel()[sel], vol[::-1].ravel()[sel],
            (np.argwhere(keep) * VOX_MM).astype(np.float32), reg_vol.ravel()[sel])
''')

# ---- 4. Troubleshoot one pair: histograms, threshold sweep, projections, coronal slices, metric table
md(r'''
## 4. Troubleshoot one pair
Change `GENE`. Red = map A, green = map B, yellow = both.
''')
code(r'''
GENE = 'IAPP'
p = pairs.set_index('gene').loc[GENE]
A, B = vec[p.map_a], vec[p.map_b]
print(p.map_a, 'vs', p.map_b)

# value histograms of non-zero voxels
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
for a_, v, f in zip(ax, [A, B], [p.map_a, p.map_b]):
    nz = v[v > 0] / 255
    a_.hist(nz, bins=np.linspace(0, 1, 41)); a_.axvline(.5, c='k', ls='--')
    a_.set_title(f'{f}: {nz.size:,} non-zero voxels ({100*nz.size/len(v):.2f}% of brain), min p={nz.min():.2f}', fontsize=9)
    a_.set_xlabel('probability')
plt.tight_layout(); plt.show()
''')
code(r'''
# threshold sweep (fixed threshold) + top-N (both maps cut to the same % of brain; NaN where N > non-zero voxels)
def sweep(a8, b8, ts=(0.004, 0.1, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), fracs=(0.005, 0.01, 0.02, 0.05, 0.1, 0.2)):
    a, b = a8 / 255., b8 / 255.
    row = {}
    for t in ts:
        x, y = a >= t, b >= t
        row[f'dice@{t}'] = 2 * (x & y).sum() / max(1, x.sum() + y.sum())
    nmax = min((a8 > 0).sum(), (b8 > 0).sum())
    for f in fracs:
        n = int(f * len(a8))
        row[f'top{f*100:g}%'] = (2 * (top_n_mask(a8, n) & top_n_mask(b8, n)).sum() / (2 * n)) if n <= nmax else np.nan
    return row
pd.Series(sweep(A, B)).round(3).to_frame(GENE).T
''')
code(r'''
# MIPs: A in red, B in green
def rgb(a8, b8, axis):
    va = np.zeros(SHAPE, np.float32); va.ravel()[IDX] = a8 / 255
    vb = np.zeros(SHAPE, np.float32); vb.ravel()[IDX] = b8 / 255
    return np.rot90(np.stack([va.max(axis), vb.max(axis), np.zeros(va.max(axis).shape)], -1))
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
for a_, axis, name in zip(ax, [2, 0, 1], ['axis 2 MIP', 'axis 0 MIP (sagittal)', 'axis 1 MIP (coronal)']):
    a_.imshow(rgb(A, B, axis)); a_.set_title(name); a_.axis('off')
plt.suptitle(f'{GENE}: red {p.map_a}, green {p.map_b}'); plt.tight_layout(); plt.show()
''')
code(r'''
# single coronal slices (array axis 1) with the binarised maps at THR, over the atlas outline
THR = 0.5
SLICES = np.linspace(110, 300, 8).astype(int)
va = np.zeros(SHAPE, np.uint8); va.ravel()[IDX] = A
vb = np.zeros(SHAPE, np.uint8); vb.ravel()[IDX] = B
fig, ax = plt.subplots(2, 4, figsize=(16, 8))
for a_, s in zip(ax.ravel(), SLICES):
    x, y = va[:, s, :] >= THR * 255, vb[:, s, :] >= THR * 255
    img = np.zeros(x.shape + (3,)); img[..., 0] = x; img[..., 1] = y
    img[(~x) & (~y) & DOM[:, s, :]] = 0.15
    a_.imshow(np.rot90(img)); a_.contour(np.rot90(atlas[:, s, :] > 0), [0.5], colors='w', linewidths=.4)
    a_.set_title(f'slice {s}  dice={2*(x&y).sum()/max(1,x.sum()+y.sum()):.2f}'); a_.axis('off')
plt.tight_layout(); plt.show()
''')
code(r'''
# full metric table for this pair, its L/R references and the volume-matched measures
pm = pd.DataFrame(pair_metrics(A, B)).set_index('region')
vm = pd.DataFrame(vm_metrics(A, B)).set_index('region')
lr = {f: pd.DataFrame(pair_metrics(*lr_inputs(vec[f]))).set_index('region') for f in [p.map_a, p.map_b]}
tab = pm[['n_a_t50', 'n_b_t50', 'soft_dice', 'dice_t30', 'dice_t50', 'dist_median_t50', 'dist_p95_t50', 'pearson']].join(
      vm[['vm_dice', 'dir_median', 'dir_p95']])
for f, d in lr.items():
    tab[f'LR_dice_t50 {f}'] = d['dice_t50']
tab.round(3)
''')

# ---- 5. Threshold sweep for all pairs
md('## 5. Threshold sweep, all pairs (whole brain)')
code(r'''
sw = pd.DataFrame({g: sweep(vec[r.map_a], vec[r.map_b]) for g, r in pairs.set_index('gene').iterrows()}).T
vol = info.set_index('map')
sw.insert(0, '%brain_nonzero A/B', [f"{vol.pct_brain_nonzero[r.map_a]:.1f}/{vol.pct_brain_nonzero[r.map_b]:.1f}"
                                    for _, r in pairs.iterrows()])
sw.to_csv(f'{OUT_NB}/threshold_sweep_pairs.csv')
sw.round(2)
''')

# ---- 6. Full run of all comparisons, or load the tables written by the scripts
md(r'''
## 6. Full run or load
`RUN_FULL = True` recomputes everything (same gene, different-gene null, L/R; ~30 min with 16 processes, fork
start method so it works in Jupyter on Linux) and writes to `outputs_notebook/`. `False` loads the CSVs the
scripts wrote to `outputs/`.
''')
code(r'''
RUN_FULL = False
N_PROC = 16

jobs = [('same_gene', r.map_a, r.map_b) for _, r in pairs.iterrows()]
for ma, mb in sorted({(r.mid_a, r.mid_b) for _, r in pairs.iterrows()}):
    jobs += [('null_diff_gene', fa, fb) for fa, fb in product(by_mid[ma], by_mid[mb])
             if fa in vec and fb in vec and gene_of(fa) != gene_of(fb)]
lr_maps = list(pairs.map_a) + list(pairs.map_b)
print(len(jobs), 'between-animal comparisons,', len(lr_maps), 'L/R')

def _tag(rows, kind, fa, fb):
    for r in rows:
        r.update(kind=kind, map_a=fa, map_b=fb, gene_a=gene_of(fa), gene_b=gene_of(fb), mid_a=mid_of(fa), mid_b=mid_of(fb))
    return rows

def _job(j):
    kind, fa, fb = j
    return (_tag(pair_metrics(vec[fa], vec[fb]), kind, fa, fb),
            _tag(vm_metrics(vec[fa], vec[fb]), kind, fa, fb))

def _lr_job(f):
    x = lr_inputs(vec[f])
    return (_tag(pair_metrics(*x), 'lr_same_map', f, f + ' (mirrored)'),
            _tag(vm_metrics(*x), 'lr_same_map', f, f + ' (mirrored)'))

if RUN_FULL:
    import multiprocessing as mp
    t0 = time.time(); r1, r2 = [], []
    with mp.get_context('fork').Pool(N_PROC) as pool:
        for i, (a_, b_) in enumerate(pool.imap(_job, jobs, chunksize=4)):
            r1 += a_; r2 += b_
            if i % 100 == 0: print(i, f'{time.time()-t0:.0f}s')
        for a_, b_ in pool.imap(_lr_job, lr_maps):
            r1 += a_; r2 += b_
    allc, allvm = pd.DataFrame(r1), pd.DataFrame(r2)
    allc.to_csv(f'{OUT_NB}/all_comparisons.csv', index=False)
    allvm.to_csv(f'{OUT_NB}/all_comparisons_volume_matched.csv', index=False)
else:
    allc  = pd.read_csv(f'{OUT}/all_comparisons.csv', dtype={'mid_a': str, 'mid_b': str})
    allvm = pd.read_csv(f'{OUT}/all_comparisons_volume_matched.csv', dtype={'mid_a': str, 'mid_b': str})
print(allc.shape, allvm.shape)
''')

# ---- 7. Summaries: pooled per region, and per pair
md('## 7. Summaries')
code(r'''
# pooled: same gene vs different-gene null vs L/R (regions: only where both maps express)
M = ['soft_dice', 'dice_t30', 'dice_t50', 'dist_median_t50', 'dist_p95_t50']
merged = allc.merge(allvm[['kind', 'map_a', 'map_b', 'region', 'vm_dice', 'dir_p95']], on=['kind', 'map_a', 'map_b', 'region'])
rows = []
for reg in ['Whole brain'] + REGION_NAMES:
    for kind in ['same_gene', 'null_diff_gene', 'lr_same_map']:
        d = merged[(merged.region == reg) & (merged.kind == kind)]
        if reg != 'Whole brain': d = d[d.expressed_both]
        rows.append(dict(region=reg, kind=kind, n=len(d), **{m: d[m].median() for m in M + ['vm_dice', 'dir_p95']}))
pooled = pd.DataFrame(rows)
pooled.round(3)
''')
code(r'''
# per pair, whole brain: value, null median, fraction of null pairs as good or better, L/R mean
rows = []
for _, p_ in pairs.iterrows():
    w = merged[merged.region == 'Whole brain']
    s = w[(w.kind == 'same_gene') & (w.gene_a == p_.gene)].iloc[0]
    n = w[(w.kind == 'null_diff_gene') & (w.mid_a == p_.mid_a) & (w.mid_b == p_.mid_b)]
    l = w[(w.kind == 'lr_same_map') & w.map_a.isin([p_.map_a, p_.map_b])]
    row = dict(gene=p_.gene, pair=f'{p_.mid_a} vs {p_.mid_b}')
    for m, lower in [('dice_t50', False), ('vm_dice', False), ('dist_p95_t50', True)]:
        row[m] = s[m]; row[m + '_null'] = n[m].median(); row[m + '_LR'] = l[m].mean()
        row[m + '_null_frac_as_good'] = ((n[m] <= s[m]) if lower else (n[m] >= s[m])).mean()
    rows.append(row)
per_pair = pd.DataFrame(rows).set_index('gene')
per_pair.round(3)
''')

# ---- assemble the notebook (nbformat 4) and write it next to this script
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                    language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'duplicate_gene_consistency.ipynb')
json.dump(nb, open(out, 'w'), indent=1)
print('wrote', out)

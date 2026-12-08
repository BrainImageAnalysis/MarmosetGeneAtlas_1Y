#!/usr/bin/env python
"""
Inter-individual consistency of reconstructed 3D gene-expression maps.

Idea: 9 genes were stained in two different marmosets. After registration to BMCR space, the two
3D probability maps (bmcr_map.nii.gz, segmentation-model output, NOT bmcr_img) of the same gene
should agree. Agreement is limited by registration error + biological variability + ISH /
segmentation noise together, so it is put next to two references:

  * NULL  : different genes, same two marmosets (all gene_x in m1 × gene_y in m2, x != y).
            Same registration, different expression -> how much agreement is expected by chance /
            from shared brain shape.
  * L/R   : left hemisphere vs mirrored right hemisphere of the SAME map (same animal, same
            section, same staining). The STPT atlas is mirror-symmetric (cortex L vs flipped R
            Dice 0.98), so this is a within-animal ceiling without inter-individual variability.

All measures are computed in 3D on the 0.1 mm BMCR grid:
  soft_dice      2·Σmin(a,b) / (Σa+Σb), probabilities in [0,1]
  dice_tXX       Dice of the binarised maps (p >= t), t = 0.3, 0.5, 0.7
  pearson        voxel-wise Pearson r inside the brain domain (whole brain only)
  dist_*_tXX     for every voxel with p >= t in A, distance (mm) to the nearest voxel with p >= t in
                 B, and vice versa. median / mean pool both directions; p95 = max of the two
                 directional 95th percentiles (HD95 convention).
Per region: the maps are restricted to the region for Dice; distances go from voxels inside the
region to the nearest voxel ANYWHERE in the other map (so region borders do not create distance).

Inputs (paths in the constants below)
  GENE_ROOT/<GENE>_1Y_<marmoset number>-<compartment>/bmcr_map.nii.gz   one folder per gene map
  BRAIN_MASK   brain mask on the BMCR grid
  ATLAS        STPT atlas labels on the BMCR grid (grouped into the coarse regions of COARSE)
Outputs (in --out, default ../outputs/)
  duplicate_gene_pairs.csv       the genes with two maps and their two marmosets
  maps_used.csv                  every map of the marmosets involved: voxels with p >= 0.5, empty or not
  all_comparisons.csv            one row per comparison and region; kind = same_gene, null_diff_gene or lr_same_map
  summary_by_pair.csv            per duplicate pair and region: value, median of its null, L/R mean, rank of the partner
  summary_pooled_by_region.csv   median and quartiles per region and kind
  run_info.json                  thresholds, regions, paths, run time
The other scripts of this folder read these tables. Order: this script, volume_matched_metrics.py,
lr_quality_filter.py, then make_figures.py, make_coronal_figures.py, qc_flag_summary.py and qc_mip_pairs.py.

Run:  ATLAS_DATA=/path/to/MarmosetGeneAtlas_1Y python duplicate_gene_consistency.py  [--out DIR] [--workers N]
  --out      output folder
  --workers  number of processes (default 12)
"""
import argparse, json, multiprocessing as mp, os, re, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, '..', '..', '..'))      # root folder of the repository
# Folder of the data release (https://neurodata.riken.jp/r/Skibbe/MarmosetGeneAtlas_1Y/): it holds by_gene_all/ and
# 0QC_map_notes.tsv. Set the environment variable ATLAS_DATA or change the default.
ATLAS_DATA = os.environ.get('ATLAS_DATA', '/path/to/MarmosetGeneAtlas_1Y')
GENE_ROOT = os.path.join(ATLAS_DATA, 'by_gene_all')
# brain mask and STPT atlas labels on the BMCR grid, at these places in the repository folder
BRAIN_MASK = os.environ.get('ATLAS_BRAIN_MASK', os.path.join(REPO, 'gene_avg_sym_2024_resliced_mask2.nii.gz'))
ATLAS = os.environ.get('ATLAS_STPT_LABELS', os.path.join(REPO, 'postprocessing', 'downstream', 'DATA', 'resliced_2024',
                       'STPT_population_average-atlas_segmentation_resliced2024.nii.gz'))
OUT_DEFAULT = os.path.join(os.path.dirname(HERE), 'outputs')

VOX_MM = 0.1          # voxel size of the BMCR grid (mm, isotropic)
THRESHOLDS = (0.3, 0.5, 0.7)   # probability thresholds of the binarised Dice and of the distances
MIN_VOX = 20          # region counts as "expressed" in a map with >= 20 voxels (0.02 mm^3) at p >= 0.5

# STPT labels (0STPT_population_average-atlas_segmentation.txt), L/R merged into coarse regions
COARSE = {
    'Cortex (incl. claustrum)':          [1, 2, 21, 22],
    'Hippocampal formation':             [17, 18],
    'Amygdala':                          [15, 16],
    'Striatum (Cd, Pu, Acb)':            [5, 6, 7, 8, 9, 10],
    'Pallidum, septum, BNST':            [25, 26, 33, 34, 36],
    'Diencephalon (Thal, Hb, STh)':      [3, 4, 27, 28, 31, 32],
    'Midbrain (SC/IC, PAG, SN)':         [11, 12, 13, 14, 29, 30],
    'Pons':                              [23, 24],
    'Cerebellum':                        [35],
    'Internal capsule':                  [19, 20],
}
UNLABELLED = 'Unlabelled (in brain mask)'
REGION_NAMES = list(COARSE) + [UNLABELLED]


# ----------------------------------------------------------------------------- data
# name of a map folder: <GENE>_1Y_<marmoset number>-<compartment>; gene_of -> gene, mid_of -> marmoset number (string)
def gene_of(folder):  return folder.split('_1Y_')[0]
def mid_of(folder):   return re.search(r'_1Y_(\d+)-', folder).group(1)


def list_maps():
    """Map folders in GENE_ROOT -> (by_mid: {marmoset number: folders}, dups: {gene: folders} of the genes that have
    more than one map)."""
    folders = sorted(f for f in os.listdir(GENE_ROOT) if '_1Y_' in f)
    by_mid = defaultdict(list)
    for f in folders:
        by_mid[mid_of(f)].append(f)
    by_gene = defaultdict(list)
    for f in folders:
        by_gene[gene_of(f)].append(f)
    dups = {g: fs for g, fs in by_gene.items() if len(fs) > 1}
    return by_mid, dups


def load_map(folder):
    """bmcr_map as raw uint8 (probability*255). Raw values are used because the header slope is not
    always 1/255 (AMOTL1_1Y_329-9: 0.00337, TGFA/DCX: 1.0) although the stored data are 0..255."""
    im = nib.load(os.path.join(GENE_ROOT, folder, 'bmcr_map.nii.gz'))
    raw = np.asarray(im.dataobj.get_unscaled())
    if raw.dtype != np.uint8:      # only NPY_1Y_369-2 (float32, k/253), which is not among the maps used here
        raw = np.round(np.asarray(im.get_fdata()) * 255).clip(0, 255).astype(np.uint8)
    return raw


class Domain:
    """Brain domain D = brain mask | atlas>0; maps are stored as uint8 vectors over D.
    shape   shape of the BMCR volume;  vol  boolean volume of D;  idx  flat indices of the voxels of D
    coords  (n, 3) position of each voxel of D in mm (voxel index * VOX_MM)
    region  index into REGION_NAMES for each voxel of D;  atlas  the label volume"""
    def __init__(self):
        mask = np.asarray(nib.load(BRAIN_MASK).dataobj) > 0
        atlas = np.asarray(nib.load(ATLAS).dataobj).astype(np.int16)
        self.shape = mask.shape
        self.vol = mask | (atlas > 0)
        self.idx = np.flatnonzero(self.vol)
        self.coords = (np.argwhere(self.vol) * VOX_MM).astype(np.float32)   # same order as idx
        reg = np.full(atlas.shape, len(REGION_NAMES) - 1, np.int8)          # default: unlabelled
        for r, (name, labels) in enumerate(COARSE.items()):
            reg[np.isin(atlas, labels)] = r
        self.region = reg.ravel()[self.idx]
        self.atlas = atlas

    def vec(self, vol):
        """Values of a 3D volume at the voxels of D (1D array, same order as idx)."""
        return vol.ravel()[self.idx]


# ----------------------------------------------------------------------------- metrics
def _dist(ca, cb, tree_a, tree_b):
    """symmetric nearest-voxel distances (mm) between point sets"""
    if len(ca) == 0 or len(cb) == 0:
        return dict(median=np.nan, mean=np.nan, p95=np.nan)
    da, _ = tree_b.query(ca, workers=1)
    db, _ = tree_a.query(cb, workers=1)
    both = np.concatenate([da, db])
    return dict(median=float(np.median(both)), mean=float(both.mean()),
                p95=float(max(np.percentile(da, 95), np.percentile(db, 95))))


def pair_metrics(a8, b8, coords, region):
    """a8, b8: uint8 vectors over the same domain. Returns list of dict rows (whole brain + regions)."""
    a = a8.astype(np.float32) / 255.
    b = b8.astype(np.float32) / 255.
    nz = np.flatnonzero((a8 > 0) | (b8 > 0))
    an, bn, rn, cn = a[nz], b[nz], region[nz], coords[nz]

    # whole-brain trees at each threshold (distances always go to the nearest voxel anywhere)
    trees = {}
    for t in THRESHOLDS:
        ma, mb = an >= t, bn >= t
        trees[t] = (ma, mb, cKDTree(cn[ma]) if ma.any() else None, cKDTree(cn[mb]) if mb.any() else None)

    rows = []
    pear = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan
    for r in [-1] + list(range(len(REGION_NAMES))):
        sel = np.ones(len(nz), bool) if r == -1 else (rn == r)
        row = dict(region='Whole brain' if r == -1 else REGION_NAMES[r])
        sa, sb = an[sel], bn[sel]
        row['n_a_t50'] = int((sa >= 0.5).sum()); row['n_b_t50'] = int((sb >= 0.5).sum())
        expressed = row['n_a_t50'] >= MIN_VOX or row['n_b_t50'] >= MIN_VOX
        row['expressed_either'] = bool(expressed)
        row['expressed_both'] = bool(row['n_a_t50'] >= MIN_VOX and row['n_b_t50'] >= MIN_VOX)
        den = sa.sum() + sb.sum()
        row['soft_dice'] = float(2 * np.minimum(sa, sb).sum() / den) if (den > 0 and (expressed or r == -1)) else np.nan
        for t in THRESHOLDS:
            ma, mb, ta, tb = trees[t]
            xa, xb = ma & sel, mb & sel
            k = f't{int(t*100):02d}'
            d = xa.sum() + xb.sum()
            row[f'dice_{k}'] = float(2 * (xa & xb).sum() / d) if (d > 0 and (expressed or r == -1)) else np.nan
            if ta is None or tb is None or not (expressed or r == -1):
                dd = dict(median=np.nan, mean=np.nan, p95=np.nan)
            else:
                dd = _dist(cn[xa], cn[xb], ta, tb) if (xa.any() and xb.any()) else \
                     _dist_one_sided(cn[xa], cn[xb], ta, tb)
            for s, v in dd.items():
                row[f'dist_{s}_{k}'] = v
        row['pearson'] = pear if r == -1 else np.nan
        rows.append(row)
    return rows


def _dist_one_sided(ca, cb, tree_a, tree_b):
    """region has voxels in only one map: distance from those voxels to the other map anywhere"""
    parts = []
    if len(ca): parts.append(tree_b.query(ca, workers=1)[0])
    if len(cb): parts.append(tree_a.query(cb, workers=1)[0])
    if not parts:
        return dict(median=np.nan, mean=np.nan, p95=np.nan)
    both = np.concatenate(parts)
    return dict(median=float(np.median(both)), mean=float(both.mean()), p95=float(np.percentile(both, 95)))


# ----------------------------------------------------------------------------- workers
_G = {}   # data shared with the worker processes: domain (Domain) and vec ({map folder: uint8 vector})

def _init(cache):
    """Initializer of the worker processes: store the shared data in _G."""
    _G.update(cache)


def _job(args):
    """One between-animal comparison, args = (kind, map folder a, map folder b) -> the rows of pair_metrics with the
    kind, map, gene and marmoset columns added."""
    kind, fa, fb = args
    D = _G['domain']
    rows = pair_metrics(_G['vec'][fa], _G['vec'][fb], D.coords, D.region)
    for r in rows:
        r.update(kind=kind, map_a=fa, map_b=fb, gene_a=gene_of(fa), gene_b=gene_of(fb),
                 mid_a=mid_of(fa), mid_b=mid_of(fb))
    return rows


def _lr_job(folder):
    """left half vs mirrored right half of the same map (flip along axis 0)."""
    D = _G['domain']
    vol = np.zeros(D.shape, np.uint8); vol.ravel()[D.idx] = _G['vec'][folder]
    dom = D.vol | D.vol[::-1]
    half = np.zeros(D.shape, bool); half[: D.shape[0] // 2] = True
    sel = np.flatnonzero((dom & half).ravel())
    coords = (np.argwhere((dom & half)) * VOX_MM).astype(np.float32)
    reg_vol = np.full(D.shape, len(REGION_NAMES) - 1, np.int8)
    for r, labels in enumerate(COARSE.values()):
        reg_vol[np.isin(D.atlas, labels)] = r
    rows = pair_metrics(vol.ravel()[sel], vol[::-1].ravel()[sel], coords, reg_vol.ravel()[sel])
    # summed signal in each half along axis 0 (signal_frac_half0 = share of the first half)
    side = vol[: D.shape[0] // 2].astype(np.int64).sum(), vol[D.shape[0] // 2:].astype(np.int64).sum()
    for r in rows:
        r.update(kind='lr_same_map', map_a=folder, map_b=folder + ' (mirrored)', gene_a=gene_of(folder),
                 gene_b=gene_of(folder), mid_a=mid_of(folder), mid_b=mid_of(folder),
                 signal_frac_half0=float(side[0] / max(1, sum(side))))
    return rows


# ----------------------------------------------------------------------------- main
def main():
    """Run all comparisons and write the tables and run_info.json to --out."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=OUT_DEFAULT)
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    # duplicate pairs
    by_mid, dups = list_maps()
    pairs = pd.DataFrame([dict(gene=g, map_a=fs[0], map_b=fs[1], mid_a=mid_of(fs[0]), mid_b=mid_of(fs[1]))
                          for g, fs in sorted(dups.items())])
    assert all(len(fs) == 2 for fs in dups.values())
    pairs.to_csv(os.path.join(args.out, 'duplicate_gene_pairs.csv'), index=False)
    print(pairs.to_string(index=False))

    # load every map of the marmosets involved (the null uses all of them); empty maps are left out
    D = Domain()
    mids = sorted(set(pairs.mid_a) | set(pairs.mid_b))
    vec, info = {}, []
    for m in mids:
        for f in by_mid[m]:
            raw = load_map(f)
            v = D.vec(raw)
            tot = int(raw.astype(np.int64).sum())
            info.append(dict(map=f, gene=gene_of(f), mid=m, n_vox_t50=int((v >= 128).sum()),
                             signal_outside_domain=float(1 - v.astype(np.int64).sum() / tot) if tot else np.nan,
                             is_empty=tot == 0))
            if tot > 0:
                vec[f] = v
    info = pd.DataFrame(info)
    info.to_csv(os.path.join(args.out, 'maps_used.csv'), index=False)
    print(f'loaded {len(vec)} maps ({info.is_empty.sum()} empty, excluded: {list(info['map'][info.is_empty])}) '
          f'in {time.time()-t0:.0f}s')

    # comparisons: same gene in two marmosets; null = every pair of different genes from the same two marmosets;
    # L/R = each duplicate map against its own mirror image
    jobs = []
    for _, p in pairs.iterrows():
        jobs.append(('same_gene', p.map_a, p.map_b))
    for ma, mb in sorted({(p.mid_a, p.mid_b) for _, p in pairs.iterrows()}):
        for fa, fb in product(by_mid[ma], by_mid[mb]):
            if fa in vec and fb in vec and gene_of(fa) != gene_of(fb):
                jobs.append(('null_diff_gene', fa, fb))
    lr_jobs = [f for f in pd.concat([pairs.map_a, pairs.map_b])]
    print(f'{len(jobs)} between-animal comparisons, {len(lr_jobs)} L/R comparisons')

    # run in parallel; the workers get the domain and the maps through _init
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('fork'), initializer=_init, initargs=(dict(domain=D, vec=vec),)) as ex:
        for i, rr in enumerate(ex.map(_job, jobs, chunksize=4)):
            rows += rr
            if i % 100 == 0:
                print(f'  {i}/{len(jobs)}  {time.time()-t0:.0f}s', flush=True)
        for rr in ex.map(_lr_job, lr_jobs):
            rows += rr
    df = pd.DataFrame(rows)
    lead = ['kind', 'gene_a', 'mid_a', 'gene_b', 'mid_b', 'region']
    df = df[lead + [c for c in df.columns if c not in lead]]
    df.to_csv(os.path.join(args.out, 'all_comparisons.csv'), index=False)

    # ---- summary: per duplicate pair, whole brain + regions
    summ = []
    for _, p in pairs.iterrows():
        nul = df[(df.kind == 'null_diff_gene') & (df.mid_a == p.mid_a) & (df.mid_b == p.mid_b)]
        same = df[(df.kind == 'same_gene') & (df.gene_a == p.gene)]
        lr = df[(df.kind == 'lr_same_map') & df.map_a.isin([p.map_a, p.map_b])]
        for reg in ['Whole brain'] + REGION_NAMES:
            s = same[same.region == reg].iloc[0]
            n = nul[nul.region == reg]
            l = lr[lr.region == reg]
            row = dict(gene=p.gene, mid_a=p.mid_a, mid_b=p.mid_b, region=reg,
                       expressed_both=bool(s.expressed_both))
            for m in ['soft_dice', 'dice_t50', 'dist_median_t50', 'dist_p95_t50', 'pearson']:
                if m == 'pearson' and reg != 'Whole brain':
                    continue
                nv = n[m].dropna()
                row[m] = s[m]
                row[f'{m}_null_median'] = float(nv.median()) if len(nv) else np.nan
                lower_is_better = m.startswith('dist')
                if len(nv) and not np.isnan(s[m]):
                    row[f'{m}_null_frac_as_good'] = float((nv <= s[m]).mean() if lower_is_better else (nv >= s[m]).mean())
                row[f'{m}_lr_mean'] = float(l[m].mean())
            # identification rank: among all genes of mid_b (and of mid_a), where does the true partner rank?
            if reg == 'Whole brain':
                ranks = []
                for src, tgt_mid, partner in [(p.map_a, p.mid_b, p.map_b), (p.map_b, p.mid_a, p.map_a)]:
                    cand = df[(df.region == reg) & (df.kind != 'lr_same_map') &
                              (((df.map_a == src) & (df.mid_b == tgt_mid)) | ((df.map_b == src) & (df.mid_a == tgt_mid)))]
                    cand = cand.assign(other=np.where(cand.map_a == src, cand.map_b, cand.map_a)).drop_duplicates('other')
                    order = cand.sort_values('soft_dice', ascending=False).other.tolist()
                    ranks.append(f'{order.index(partner)+1}/{len(order)}')
                row['rank_soft_dice_a_in_b'], row['rank_soft_dice_b_in_a'] = ranks
            summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(args.out, 'summary_by_pair.csv'), index=False)

    # ---- pooled overview per region (same gene vs null vs L/R)
    pooled = []
    for reg in ['Whole brain'] + REGION_NAMES:
        for kind in ['same_gene', 'null_diff_gene', 'lr_same_map']:
            d = df[(df.region == reg) & (df.kind == kind)]
            if reg != 'Whole brain':
                d = d[d.expressed_both]
            row = dict(region=reg, kind=kind, n=len(d))
            for m in ['soft_dice', 'dice_t30', 'dice_t50', 'dice_t70', 'pearson',
                      'dist_median_t50', 'dist_mean_t50', 'dist_p95_t50']:
                v = d[m].dropna()
                row[f'{m}_median'] = float(v.median()) if len(v) else np.nan
                row[f'{m}_q25'] = float(v.quantile(.25)) if len(v) else np.nan
                row[f'{m}_q75'] = float(v.quantile(.75)) if len(v) else np.nan
            pooled.append(row)
    pd.DataFrame(pooled).to_csv(os.path.join(args.out, 'summary_pooled_by_region.csv'), index=False)

    json.dump(dict(thresholds=THRESHOLDS, min_vox=MIN_VOX, coarse_regions=COARSE, gene_root=GENE_ROOT,
                   atlas=ATLAS, brain_mask=BRAIN_MASK, n_domain_vox=int(len(D.idx)),
                   runtime_s=round(time.time() - t0)),
              open(os.path.join(args.out, 'run_info.json'), 'w'), indent=1)
    print(f'done in {time.time()-t0:.0f}s -> {args.out}')


if __name__ == '__main__':
    main()

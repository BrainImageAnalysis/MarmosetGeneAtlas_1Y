#!/usr/bin/env python
"""
Add-on to duplicate_gene_consistency.py: measures that do not depend on how much signal each brain has.

Why: in 4 of 9 duplicate pairs the two maps differ 6-77x in volume (p >= 0.5): CDH8, IAPP, CDH2, CALCR.
That is a staining / detection-sensitivity difference, and caps Dice at 2*min/(a+b) however good the
registration. Two complementary measures:

  vm_dice           volume-matched Dice: each map binarised at its own top-N voxels (by probability),
                    N = the smaller map's volume at p >= 0.5. Same-size masks -> Dice reflects only WHERE
                    the strongest expression is, not how much was detected.
  dir_median/p95    directional distance (mm) from every voxel (p >= 0.5) of the SPARSER map to the nearest
                    voxel (p >= 0.5) of the DENSER map. Small if the sparse map's signal lands where the
                    dense map has signal, i.e. sensitive to misregistration but not to under-detection.

Same comparison set as the main script (same gene, different-gene null, left vs mirrored right).
Whole brain + coarse regions (regions: vm_dice restricted to region with the whole-brain N-matched masks;
directional distances from sparse-map voxels in the region to the dense map anywhere).

Reads   ../outputs/duplicate_gene_pairs.csv and all_comparisons.csv (written by duplicate_gene_consistency.py; they
        give the list of comparisons) and the bmcr_map of every map in that list.
Writes  ../outputs/all_comparisons_volume_matched.csv (one row per comparison and region) and
        summary_by_pair_volume_matched.csv (per duplicate pair and region: value, median of its null, L/R mean).

Run:  ~/projects_mnt/.venv/bin/python volume_matched_metrics.py   (reads/writes ../outputs)
"""
import multiprocessing as mp, os, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import duplicate_gene_consistency as base  # noqa: E402

OUT = base.OUT_DEFAULT
_G = {}   # data shared with the worker processes: domain (Domain) and vec ({map folder: uint8 vector})


def top_n_mask(v, n):
    """boolean mask of the n highest-probability voxels (ties broken by index, deterministic)"""
    m = np.zeros(len(v), bool)
    if n > 0:
        m[np.argpartition(-v.astype(np.int16), n - 1)[:n]] = True
    return m


def vm_metrics(a8, b8, coords, region):
    """a8, b8: uint8 vectors (probability * 255) over the same domain; coords: (n, 3) voxel positions in mm; region:
    region index per voxel. Returns one row for the whole brain and one per region with vm_dice, the directional
    distances (mm, sparser map -> denser map) and the voxel counts. Values from fewer than MIN_VOX voxels are NaN."""
    na, nb = int((a8 >= 128).sum()), int((b8 >= 128).sum())
    n = min(na, nb)
    ma, mb = top_n_mask(a8, n), top_n_mask(b8, n)
    sparse, dense = (a8, b8) if na <= nb else (b8, a8)
    cs, cd = sparse >= 128, dense >= 128
    tree = cKDTree(coords[cd]) if cd.any() else None
    d = tree.query(coords[cs], workers=1)[0] if (tree is not None and cs.any()) else np.array([])
    reg_s = region[cs]
    rows = []
    for r in [-1] + list(range(len(base.REGION_NAMES))):
        sel = np.ones(len(a8), bool) if r == -1 else (region == r)
        xa, xb = ma & sel, mb & sel
        den = xa.sum() + xb.sum()
        dr = d if r == -1 else d[reg_s == r]
        rows.append(dict(region='Whole brain' if r == -1 else base.REGION_NAMES[r],
                         n_matched=n, vol_ratio=max(na, nb) / max(1, n),
                         vm_n_a=int(xa.sum()), vm_n_b=int(xb.sum()),
                         vm_dice=float(2 * (xa & xb).sum() / den) if den >= base.MIN_VOX else np.nan,
                         dir_n=len(dr),
                         dir_median=float(np.median(dr)) if len(dr) >= base.MIN_VOX else np.nan,
                         dir_mean=float(dr.mean()) if len(dr) >= base.MIN_VOX else np.nan,
                         dir_p95=float(np.percentile(dr, 95)) if len(dr) >= base.MIN_VOX else np.nan))
    return rows


# initializer of the worker processes: store the shared data in _G
def _init(c): _G.update(c)


def _job(args):
    """One between-animal comparison, args = (kind, map folder a, map folder b) -> the rows of vm_metrics with the
    kind, map, gene and marmoset columns added."""
    kind, fa, fb = args
    D = _G['domain']
    rows = vm_metrics(_G['vec'][fa], _G['vec'][fb], D.coords, D.region)
    for r in rows:
        r.update(kind=kind, map_a=fa, map_b=fb, gene_a=base.gene_of(fa), gene_b=base.gene_of(fb),
                 mid_a=base.mid_of(fa), mid_b=base.mid_of(fb))
    return rows


def _lr_job(folder):
    """First half along axis 0 against the mirrored second half of the same map (as in duplicate_gene_consistency.py)."""
    D = _G['domain']
    vol = np.zeros(D.shape, np.uint8); vol.ravel()[D.idx] = _G['vec'][folder]
    dom = D.vol | D.vol[::-1]
    half = np.zeros(D.shape, bool); half[: D.shape[0] // 2] = True
    keep = dom & half
    sel = np.flatnonzero(keep.ravel())
    coords = (np.argwhere(keep) * base.VOX_MM).astype(np.float32)
    reg_vol = np.full(D.shape, len(base.REGION_NAMES) - 1, np.int8)
    for r, labels in enumerate(base.COARSE.values()):
        reg_vol[np.isin(D.atlas, labels)] = r
    rows = vm_metrics(vol.ravel()[sel], vol[::-1].ravel()[sel], coords, reg_vol.ravel()[sel])
    for r in rows:
        r.update(kind='lr_same_map', map_a=folder, map_b=folder + ' (mirrored)', gene_a=base.gene_of(folder),
                 gene_b=base.gene_of(folder), mid_a=base.mid_of(folder), mid_b=base.mid_of(folder))
    return rows


def main():
    """Compute the volume-matched measures for every comparison of all_comparisons.csv and write the two tables."""
    t0 = time.time()
    pairs = pd.read_csv(os.path.join(OUT, 'duplicate_gene_pairs.csv'), dtype={'mid_a': str, 'mid_b': str})
    prev = pd.read_csv(os.path.join(OUT, 'all_comparisons.csv'), dtype={'mid_a': str, 'mid_b': str})
    # the same between-animal comparisons as in all_comparisons.csv, and the L/R comparison of each duplicate map
    jobs = prev[(prev.region == 'Whole brain') & (prev.kind != 'lr_same_map')][['kind', 'map_a', 'map_b']]
    jobs = [tuple(x) for x in jobs.itertuples(index=False)]
    lr_jobs = list(pairs.map_a) + list(pairs.map_b)

    D = base.Domain()
    need = sorted({j[1] for j in jobs} | {j[2] for j in jobs})
    vec = {f: D.vec(base.load_map(f)) for f in need}
    print(f'loaded {len(vec)} maps in {time.time()-t0:.0f}s; {len(jobs)} + {len(lr_jobs)} comparisons', flush=True)

    rows = []
    with ProcessPoolExecutor(16, mp_context=mp.get_context('fork'), initializer=_init,
                             initargs=(dict(domain=D, vec=vec),)) as ex:
        for i, rr in enumerate(ex.map(_job, jobs, chunksize=4)):
            rows += rr
            if i % 100 == 0:
                print(f'  {i}/{len(jobs)} {time.time()-t0:.0f}s', flush=True)
        for rr in ex.map(_lr_job, lr_jobs):
            rows += rr
    df = pd.DataFrame(rows)
    lead = ['kind', 'gene_a', 'mid_a', 'gene_b', 'mid_b', 'region']
    df = df[lead + [c for c in df.columns if c not in lead]]
    df.to_csv(os.path.join(OUT, 'all_comparisons_volume_matched.csv'), index=False)

    # summary per duplicate pair and region
    summ = []
    for _, p in pairs.iterrows():
        nul = df[(df.kind == 'null_diff_gene') & (df.mid_a == p.mid_a) & (df.mid_b == p.mid_b)]
        same = df[(df.kind == 'same_gene') & (df.gene_a == p.gene)]
        lr = df[(df.kind == 'lr_same_map') & df.map_a.isin([p.map_a, p.map_b])]
        for reg in ['Whole brain'] + base.REGION_NAMES:
            s = same[same.region == reg].iloc[0]
            row = dict(gene=p.gene, mid_a=p.mid_a, mid_b=p.mid_b, region=reg, vol_ratio=s.vol_ratio)
            for m, lower in [('vm_dice', False), ('dir_median', True), ('dir_p95', True)]:
                nv = nul[nul.region == reg][m].dropna()
                row[m] = s[m]
                row[f'{m}_null_median'] = float(nv.median()) if len(nv) else np.nan
                row[f'{m}_null_frac_as_good'] = (float((nv <= s[m]).mean() if lower else (nv >= s[m]).mean())
                                                 if len(nv) and not np.isnan(s[m]) else np.nan)
                row[f'{m}_lr_mean'] = float(lr[lr.region == reg][m].mean())
            summ.append(row)
    pd.DataFrame(summ).to_csv(os.path.join(OUT, 'summary_by_pair_volume_matched.csv'), index=False)
    print(f'done {time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()

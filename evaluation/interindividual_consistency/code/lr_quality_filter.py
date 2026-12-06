#!/usr/bin/env python
"""
Quality-filtered analysis: keep only maps whose own left/right symmetry is good.

Rationale: the left hemisphere vs mirrored right hemisphere of ONE map (L/R Dice) measures map
quality without using the other animal, so it can be used as an inclusion criterion without
looking at the outcome (same-gene agreement between animals). It is applied identically to the
duplicate-gene maps AND to the different-gene null maps, otherwise the null would be unfairly
noisier than the filtered same-gene set.

Step 1: whole-brain L/R Dice (p >= 0.5) and soft Dice for every map of the involved marmosets
        -> outputs/lr_all_maps.csv
Step 2: for each L/R threshold, drop every map below it and re-summarise the existing
        all_comparisons*.csv (no metric is recomputed) -> outputs/lr_filtered/

Reads   outputs/duplicate_gene_pairs.csv, maps_used.csv, all_comparisons.csv (duplicate_gene_consistency.py),
        all_comparisons_volume_matched.csv (volume_matched_metrics.py) and the bmcr_map of every map used.
Writes  outputs/lr_all_maps.csv
        outputs/lr_filtered/summary_by_pair_lr_filtered.csv, summary_pooled_lr_filtered.csv (all thresholds, column
        threshold) and map_inclusion.csv (one pass_<threshold> column per threshold)

Run:  ~/projects_mnt/.venv/bin/python lr_quality_filter.py [--recompute]
  --recompute  compute lr_all_maps.csv again even if it exists
"""
import argparse, multiprocessing as mp, os, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import duplicate_gene_consistency as base  # noqa: E402

OUT = base.OUT_DEFAULT
OUT_F = os.path.join(OUT, 'lr_filtered')
LR_CSV = os.path.join(OUT, 'lr_all_maps.csv')
THRESH = (0.3, 0.4, 0.5)          # L/R Dice thresholds; the summaries are written for each of them
_G = {}                           # data shared with the worker processes: D (Domain)


# initializer of the worker processes: store the shared data in _G
def _init(c): _G.update(c)


def _lr(folder):
    """L/R scores of one map over the whole brain: the first half along axis 0 against the mirrored second half,
    as Dice at p >= 0.5 (lr_dice_t50) and soft Dice (lr_soft_dice)."""
    D = _G['D']
    vol = np.zeros(D.shape, np.uint8); vol.ravel()[D.idx] = base.load_map(folder).ravel()[D.idx]
    h = D.shape[0] // 2
    dom = (D.vol | D.vol[::-1])[:h]
    a = vol[:h][dom]; b = vol[::-1][:h][dom]
    fa, fb = a / 255., b / 255.
    ma, mb = a >= 128, b >= 128
    den = ma.sum() + mb.sum()
    return dict(map=folder, gene=base.gene_of(folder), mid=base.mid_of(folder),
                n_vox_t50=int((vol >= 128).sum()),
                lr_dice_t50=float(2 * (ma & mb).sum() / den) if den else np.nan,
                lr_soft_dice=float(2 * np.minimum(fa, fb).sum() / (fa.sum() + fb.sum())) if fa.sum() + fb.sum() else np.nan)


def compute_lr():
    """L/R scores of every non-empty map of maps_used.csv -> outputs/lr_all_maps.csv. Returns the table."""
    pairs = pd.read_csv(os.path.join(OUT, 'duplicate_gene_pairs.csv'), dtype=str)
    info = pd.read_csv(os.path.join(OUT, 'maps_used.csv'), dtype={'mid': str})
    maps = info.loc[~info.is_empty, 'map'].tolist()
    D = base.Domain()
    t0 = time.time()
    with ProcessPoolExecutor(12, mp_context=mp.get_context('fork'), initializer=_init, initargs=(dict(D=D),)) as ex:
        rows = list(ex.map(_lr, maps))
    lr = pd.DataFrame(rows)
    lr['is_duplicate'] = lr['map'].isin(set(pairs.map_a) | set(pairs.map_b))
    lr.to_csv(LR_CSV, index=False)
    print(f'L/R for {len(lr)} maps in {time.time()-t0:.0f}s')
    return lr


def summarise(t, lr, a, v, pairs):
    """Summaries after dropping every map with lr_dice_t50 < t.
    lr: table of lr_all_maps.csv; a: all_comparisons.csv; v: all_comparisons_volume_matched.csv; pairs: duplicate pairs.
    Returns (rows per duplicate pair and region, pooled rows per region, kind and metric)."""
    keep = set(lr['map'][lr.lr_dice_t50 >= t])
    # keep a comparison only if both of its maps pass
    ok = lambda d: d[d.map_a.isin(keep) & d.map_b.str.replace(' (mirrored)', '', regex=False).isin(keep)]
    a, v = ok(a), ok(v)
    rows, pooled = [], []
    pk = pairs[pairs.map_a.isin(keep) & pairs.map_b.isin(keep)]
    for _, p in pk.iterrows():
        for reg in ['Whole brain'] + base.REGION_NAMES:
            r = dict(threshold=t, gene=p.gene, mid_a=p.mid_a, mid_b=p.mid_b, region=reg)
            for df, ms in [(a, ['dice_t50', 'soft_dice', 'dist_p95_t50']), (v, ['vm_dice', 'dir_p95'])]:
                d = df[df.region == reg]
                s = d[(d.kind == 'same_gene') & (d.gene_a == p.gene)]
                n = d[(d.kind == 'null_diff_gene') & (d.mid_a == p.mid_a) & (d.mid_b == p.mid_b)]
                l = d[(d.kind == 'lr_same_map') & d.map_a.isin([p.map_a, p.map_b])]
                if 'expressed_both' in d and reg != 'Whole brain':
                    r['expressed_both'] = bool(s.expressed_both.iloc[0])
                for m in ms:
                    sv, nv = s[m].iloc[0], n[m].dropna()
                    lower = m.startswith('dist') or m.startswith('dir')
                    r[m] = sv
                    r[f'{m}_null_median'] = nv.median() if len(nv) else np.nan
                    r[f'{m}_null_frac_as_good'] = ((nv <= sv) if lower else (nv >= sv)).mean() if len(nv) and not np.isnan(sv) else np.nan
                    r[f'{m}_lr_mean'] = l[m].mean()
                    r['n_null'] = len(nv) if m == 'dice_t50' else r.get('n_null')
            if reg == 'Whole brain':    # identification rank among the KEPT genes of the other animal
                w = a[(a.region == reg) & (a.kind != 'lr_same_map')]
                ranks = []
                for src, tgt, partner in [(p.map_a, p.mid_b, p.map_b), (p.map_b, p.mid_a, p.map_a)]:
                    c = w[((w.map_a == src) & (w.mid_b == tgt)) | ((w.map_b == src) & (w.mid_a == tgt))]
                    c = c.assign(other=np.where(c.map_a == src, c.map_b, c.map_a)).drop_duplicates('other')
                    order = c.sort_values('soft_dice', ascending=False).other.tolist()
                    ranks.append(f'{order.index(partner)+1}/{len(order)}')
                r['rank_a_in_b'], r['rank_b_in_a'] = ranks
            rows.append(r)
    # pooled: same gene vs null vs L/R, restricted to the animal pairs that still have a duplicate
    mp_keep = {(p.mid_a, p.mid_b) for _, p in pk.iterrows()}
    for reg in ['Whole brain'] + base.REGION_NAMES:
        for kind in ['same_gene', 'null_diff_gene', 'lr_same_map']:
            for df, ms in [(a, ['dice_t50', 'soft_dice', 'dist_p95_t50']), (v, ['vm_dice', 'dir_p95'])]:
                d = df[(df.region == reg) & (df.kind == kind)]
                if kind == 'same_gene':
                    d = d[d.gene_a.isin(pk.gene)]
                elif kind == 'null_diff_gene':
                    d = d[[(x, y) in mp_keep for x, y in zip(d.mid_a, d.mid_b)]]
                else:
                    d = d[d.map_a.isin(set(pk.map_a) | set(pk.map_b))]
                if reg != 'Whole brain' and 'expressed_both' in d:
                    d = d[d.expressed_both]
                for m in ms:
                    x = d[m].dropna()
                    pooled.append(dict(threshold=t, region=reg, kind=kind, metric=m, n=len(x),
                                       median=x.median() if len(x) else np.nan,
                                       q25=x.quantile(.25) if len(x) else np.nan,
                                       q75=x.quantile(.75) if len(x) else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(pooled)


def main():
    """Compute or load the L/R scores, then write the summaries for every threshold in THRESH and print an overview."""
    ap = argparse.ArgumentParser(); ap.add_argument('--recompute', action='store_true')
    args = ap.parse_args()
    lr = compute_lr() if (args.recompute or not os.path.exists(LR_CSV)) else pd.read_csv(LR_CSV, dtype={'mid': str})
    os.makedirs(OUT_F, exist_ok=True)
    a = pd.read_csv(os.path.join(OUT, 'all_comparisons.csv'), dtype={'mid_a': str, 'mid_b': str})
    v = pd.read_csv(os.path.join(OUT, 'all_comparisons_volume_matched.csv'), dtype={'mid_a': str, 'mid_b': str})
    pairs = pd.read_csv(os.path.join(OUT, 'duplicate_gene_pairs.csv'), dtype=str)
    S, P = [], []
    for t in THRESH:
        s, p = summarise(t, lr, a, v, pairs)
        S.append(s); P.append(p)
    S, P = pd.concat(S), pd.concat(P)
    S.to_csv(os.path.join(OUT_F, 'summary_by_pair_lr_filtered.csv'), index=False)
    P.to_csv(os.path.join(OUT_F, 'summary_pooled_lr_filtered.csv'), index=False)
    excl = lr.assign(**{f'pass_{t}': lr.lr_dice_t50 >= t for t in THRESH})
    excl.to_csv(os.path.join(OUT_F, 'map_inclusion.csv'), index=False)
    print(lr.lr_dice_t50.describe())
    print(lr[lr.is_duplicate].sort_values('lr_dice_t50')[['map', 'lr_dice_t50', 'n_vox_t50']].to_string(index=False))
    for t in THRESH:
        print(f'\n=== L/R Dice >= {t}: maps kept {int((lr.lr_dice_t50 >= t).sum())}/{len(lr)}')
        w = P[(P.threshold == t) & (P.region.isin(['Whole brain', 'Cortex (incl. claustrum)']))]
        print(w.pivot_table(index=['region', 'metric'], columns='kind', values=['median', 'n']).round(2).to_string())
        print(S[(S.threshold == t) & (S.region == 'Whole brain')][['gene', 'dice_t50', 'dice_t50_null_median',
              'dice_t50_null_frac_as_good', 'vm_dice', 'dist_p95_t50', 'dist_p95_t50_null_median', 'n_null',
              'rank_a_in_b', 'rank_b_in_a']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()

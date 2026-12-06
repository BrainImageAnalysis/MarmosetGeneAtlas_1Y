#!/usr/bin/env python
"""
Re-summarise the inter-individual comparison after excluding the maps that carry a curated QC flag
(map_qc_notes.tsv, path in QC; qc_status == 'caution'). The flagged maps are removed everywhere:
from the same-gene pairs, from the different-gene null and from the L/R reference. No metric is
recomputed. Uses summarise() from lr_quality_filter.py with a 0/1 pass column.
Reads   the QC table (QC; columns record = map folder name, qc_status), outputs/lr_all_maps.csv (list of maps),
        outputs/all_comparisons.csv, all_comparisons_volume_matched.csv and duplicate_gene_pairs.csv.
Writes  outputs/qc_flag_filtered/summary_by_pair_qc_filtered.csv and summary_pooled_qc_filtered.csv.
Run: ~/projects_mnt/.venv/bin/python qc_flag_summary.py     (no arguments)
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lr_quality_filter as lq  # noqa: E402

QC = '/home/username/projects_mnt/shimogori_adult/revision2026/map_qc/map_qc_notes.tsv'
OUTQ = os.path.join(lq.OUT, 'qc_flag_filtered')


def main():
    """Write the two summaries without the flagged maps and print an overview."""
    os.makedirs(OUTQ, exist_ok=True)
    qc = pd.read_csv(QC, sep='\t')
    flagged = set(qc.loc[qc.qc_status == 'caution', 'record'])
    lr = pd.read_csv(lq.LR_CSV, dtype={'mid': str})
    lr['lr_dice_t50'] = (~lr['map'].isin(flagged)).astype(float)     # 1 = keep, 0 = flagged
    a = pd.read_csv(os.path.join(lq.OUT, 'all_comparisons.csv'), dtype={'mid_a': str, 'mid_b': str})
    v = pd.read_csv(os.path.join(lq.OUT, 'all_comparisons_volume_matched.csv'), dtype={'mid_a': str, 'mid_b': str})
    pairs = pd.read_csv(os.path.join(lq.OUT, 'duplicate_gene_pairs.csv'), dtype=str)
    # summarise() keeps the maps whose lr_dice_t50 column is >= 0.5: here that column is the 0/1 pass column
    s, p = lq.summarise(0.5, lr, a, v, pairs)
    s.drop(columns='threshold').to_csv(os.path.join(OUTQ, 'summary_by_pair_qc_filtered.csv'), index=False)
    p.drop(columns='threshold').to_csv(os.path.join(OUTQ, 'summary_pooled_qc_filtered.csv'), index=False)
    print('flagged maps:', sorted(flagged))
    w = p[p.region.isin(['Whole brain', 'Cortex (incl. claustrum)'])]
    print(w.pivot_table(index=['region', 'metric'], columns='kind', values=['median', 'n']).round(2).to_string())
    print(s[s.region == 'Whole brain'][['gene', 'dice_t50', 'dice_t50_null_median', 'dice_t50_null_frac_as_good',
          'vm_dice', 'dist_p95_t50', 'dist_p95_t50_null_median', 'n_null', 'rank_a_in_b', 'rank_b_in_a']].round(3).to_string(index=False))
    for reg in ['Hippocampal formation', 'Amygdala', 'Striatum (Cd, Pu, Acb)', 'Diencephalon (Thal, Hb, STh)', 'Midbrain (SC/IC, PAG, SN)']:
        x = p[(p.region == reg) & (p.metric == 'dice_t50')].set_index('kind')['median'].round(2).to_dict()
        print(reg, x)


if __name__ == '__main__':
    main()

"""Figures and summary table of the CGE analysis, made from saved outputs only.

This is the code behind every cross-parcellation figure and every Fig. 3 panel. CGE_vs_distance_summary.ipynb calls
these functions. Nothing is refitted except the curves drawn in F3, which are recomputed from the cached gene matrices; the
λ values in their legends come from each parcellation's results.json.

Run (about 2 min; no gene volumes are read):
    cd 1_CGE/CODE
    python make_figures.py                # everything
    python make_figures.py --only fig3    # just the Fig. 3 panels
    parts: table, checks, F1, F2, F3, F4, fig3, copy, S6S7

Reads (all under the results folder RESDIR = 1_CGE/OUTPUTS/onestack/, written by the pipeline; CGE_RESDIR overrides):
    <atlas>/results.json, <atlas>/tables/*.csv, cache/<atlas>.npz, summary_all_atlases.csv,
    PARCDIR/anat_stpt300/{parcellation.npy, parcel_regions.csv} (PARCDIR = OUTPUTS/fullvox_ninit5/parcellations, CGE_PARCDIR overrides),
    and the atlas segmentations in downstream/DATA/resliced_2024/

Writes:
    tables  -> RESDIR/summary/   T0_all_parcellations.{csv,md,png}, README.md
    figures -> FIGDIR = VIS/onestack/ (CGE_FIGDIR overrides)
                 fig3/                      Fig3a–d panels and Fig3_combined (png 300/250 dpi + svg)
                 across_parcellations/      F1–F4 (png 200 dpi + svg)
                 parcellation_checks/       slice views of chosen parcellations, overview of the anat_* parcellations
                 supplementary_anat_stpt300/  copies of the primary run's S2–S10 figures (made by CGE_vs_distance.ipynb)
"""
import os
import sys
import json
import time
import glob
import shutil
import argparse

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))              # CODE
sys.path.insert(0, HERE)
import cge_core as cg                                          # noqa: E402
import run_cge_vs_distance as runner                           # noqa: E402  summary() = collect every results.json

ROOT1 = os.path.normpath(os.path.join(HERE, '..')) + '/'    # 1_CGE/
RESDIR = runner.RESDIR                                         # OUTPUTS/onestack (env CGE_RESDIR overrides)
SUMDIR = RESDIR + '/summary'                                   # tables
# parcellations and gene matrices: written by make_anat_parcellations.py, read by CGE_vs_distance.ipynb (PARC)
PARCDIR = os.environ.get('CGE_PARCDIR', ROOT1 + 'OUTPUTS/fullvox_ninit5/parcellations')
FIGDIR = os.environ.get('CGE_FIGDIR', ROOT1 + 'VIS/onestack')  # figures
SUB = {k: f'{FIGDIR}/{k}' for k in ['fig3', 'across_parcellations', 'parcellation_checks', 'supplementary_anat_stpt300']}
SEGDIR = os.path.normpath(os.path.join(HERE, '../../DATA/resliced_2024')) + '/'
SEGFILE = {'stpt': 'STPT_population_average-atlas_segmentation_resliced2024.nii.gz', 'bma': 'BMA_atlas_segmentation_resliced2024.nii.gz',
           'mbm': 'MBM_subcortical_and_cortex_vH_char_resliced2024.nii.gz', 'mbca': 'MBCA_atlas_segmentation_resliced2024.nii.gz'}
PRIMARY_ATLAS = 'anat_stpt300'
PRIM = dict(norm='gene_z', pca_var=None)                       # primary CGE definition (= PRIMARY in CGE_vs_distance.ipynb)

# svg text stays text (editable text boxes, not glyph outlines), font Arial (laid out with Liberation Sans, which has
# Arial's letter widths; _save names it Arial in the svg).
matplotlib.rcParams.update({'svg.fonttype': 'none', 'font.family': 'sans-serif',
                            'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans']})


def _dirs():
    """create the table folder (SUMDIR) and the figure folders (SUB)"""
    os.makedirs(SUMDIR, exist_ok=True)
    for d in SUB.values():
        os.makedirs(d, exist_ok=True)


def _save(fig, folder, name, dpi=200, **kw):
    """png (dpi as given) + svg"""
    fig.savefig(f'{folder}/{name}.png', dpi=dpi, **kw); fig.savefig(f'{folder}/{name}.svg', dpi=dpi, **kw)
    svg_font_arial(f'{folder}/{name}.svg')


def svg_font_arial(path):
    """replace the font name Liberation Sans by Arial in the svg file `path`"""
    s = open(path).read()
    open(path, 'w').write(s.replace("'Liberation Sans'", 'Arial').replace('"Liberation Sans"', 'Arial').replace('Liberation Sans', 'Arial'))


# ---------------------------------------------------------------------------------------------------------------
# 1. Summary table (T0): one row per parcellation
# ---------------------------------------------------------------------------------------------------------------
def build_table(refresh=True):
    """TABLE (DataFrame, one row per parcellation) and sm (summary_all_atlases.csv indexed by atlas).
    T0_all_parcellations.csv / .md go to SUMDIR."""
    _dirs()
    if refresh:
        runner.summary()                                       # refresh summary_all_atlases.csv from every results.json
    # ov: one row per parcellation (coverage, parcels, dropped regions, volumes), written by section 2 of the primary run
    ov = pd.read_csv(f'{RESDIR}/{PRIMARY_ATLAS}/tables/S2_parcellation_overview.csv')
    # sm: one row per parcellation with λ, its two-way bootstrap CI and the Lau-pipeline λ (from each run's results.json)
    sm = pd.read_csv(RESDIR + '/summary_all_atlases.csv').set_index('atlas')
    rows = []
    for _, r in ov.iterrows():
        n = r['parcellation']; s = sm.loc[n] if n in sm.index else None
        rows.append({'parcellation': n, 'group': r['group'], 'coverage': r['coverage'],
                     'respects region boundaries': r['respects_region_boundaries'], 'parcels': int(r['parcels']),
                     'regions dropped': r['regions_dropped'],
                     'mean parcel volume (mm³) [central 95% of parcels]': f"{r['mean_parcel_volume_mm3']:.2f} [{r['parcel_volume_95pct_range_mm3']}]",
                     'parcel volume CV': r['parcel_volume_cv'],
                     'λ (mm) [95% CI]': f"{s['lam']:.2f} [{s['lam_lo']:.2f}–{s['lam_hi']:.2f}]" if s is not None else 'not run',
                     'λ, Lau et al. pipeline (mm)': f"{s['lam_lau_exact']:.2f}" if s is not None else '',
                     'saved at': r['saved_at'].replace(ROOT1 + 'OUTPUTS/', 'OUTPUTS/')})
    TABLE = pd.DataFrame(rows)
    order = {'anat': 0, 'comparison: boundaries ignored': 1, 'anat, rounded down': 2}
    TABLE = TABLE.sort_values(['group', 'parcellation'], key=lambda c: c.map(order) if c.name == 'group' else c).reset_index(drop=True)
    TABLE.to_csv(SUMDIR + '/T0_all_parcellations.csv', index=False)
    with open(SUMDIR + '/T0_all_parcellations.md', 'w') as f:
        f.write(TABLE.to_markdown(index=False))
    return TABLE, sm


def table_readme_and_image(TABLE):
    """the key columns as summary/README.md (markdown) and summary/T0_all_parcellations.png (image), rows coloured by group"""
    KEY = ['parcellation', 'coverage', 'respects region boundaries', 'parcels', 'regions dropped',
           'mean parcel volume (mm³) [central 95% of parcels]', 'λ (mm) [95% CI]']
    K = TABLE[KEY].copy()
    role = {'anat': 'used (boundaries respected)', 'comparison: boundaries ignored': 'comparison (boundaries ignored)', 'anat, rounded down': 'comparison (pieces rounded down)'}
    K.insert(1, 'role', TABLE['group'].map(role))
    loc = TABLE[['parcellation', 'saved at']]
    with open(SUMDIR + '/README.md', 'w') as f:
        f.write('# All parcellations: summary table\n\n'
                f'Made by `CODE/make_figures.py` (called from `CGE_vs_distance_summary.ipynb`) on {time.strftime("%Y-%m-%d %H:%M")}. '
                f'Primary parcellation: **{PRIMARY_ATLAS}**. Figures: `VIS/onestack/`. '
                'Each parcellation as NIfTI (analysed parcels only): `parcellations/nifti/`.\n\n'
                '- **λ (mm) [95% CI]:** correlation length from CGE(d) = A·exp(−d/λ) + f₀ fitted to all parcel pairs (genes z-scored, no PCA); 95% CI from the marmoset × parcel bootstrap (B = 1000).\n'
                '- **Parcel volume:** the mean, and in brackets the range covering the central 95% of parcels. This is the spread across parcels, not a confidence interval; the mean is exact.\n'
                '- **Regions dropped:** regions smaller than 75% of one target parcel (`anat_*` rule). The share of the labelled volume is in brackets.\n'
                '- **Reporting:**\n'
                '  - `anat_stpt300` is the primary result.\n'
                '  - The other boundary-respecting whole-brain parcellations (STPT 200, BMA, MBM at 200/300) show that the choice of atlas does not matter.\n'
                '  - MBCA covers essentially only the cortex, so it is compared with the cortex-only parcellations.\n'
                '  - The boundary-ignoring parcellations go in the Supplement.\n'
                '  - `anatsep290` and `subcortex288` (pieces per region rounded down) are kept for comparison only.\n\n'
                '![table](T0_all_parcellations.png)\n\n' + K.to_markdown(index=False) +
                '\n\n## Where each parcellation is saved (under `1_CGE/`)\n\n' + loc.to_markdown(index=False) +
                '\n\nFull table, including Lau-pipeline λ and parcel volume CV: `T0_all_parcellations.csv` / `.md`.\n')
    colours = {'used (boundaries respected)': '#fde0dd', 'comparison (boundaries ignored)': '#eeeeee', 'comparison (pieces rounded down)': '#deebf7'}
    fig, ax = plt.subplots(figsize=(17, 0.36 * len(K) + 1)); ax.axis('off')
    tb = ax.table(cellText=K.values, colLabels=[c.replace(' [central 95% of parcels]', '\n[central 95%]').replace('respects region boundaries', 'respects\nboundaries') for c in K.columns],
                  cellLoc='left', loc='center', colWidths=[.12, .14, .19, .055, .04, .17, .12, .095])
    tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.35)
    for (r_, c_), cell_ in tb.get_celld().items():
        if r_ == 0:
            cell_.set_text_props(weight='bold'); cell_.set_facecolor('#d9d9d9'); cell_.set_height(cell_.get_height() * 1.6)
        else:
            cell_.set_facecolor(colours[K.iloc[r_ - 1]['role']])
            if K.iloc[r_ - 1]['parcellation'] == PRIMARY_ATLAS:
                cell_.set_text_props(weight='bold')
    plt.tight_layout(); fig.savefig(SUMDIR + '/T0_all_parcellations.png', dpi=200, bbox_inches='tight')
    return fig


# ---------------------------------------------------------------------------------------------------------------
# 2. Sanity check: slices of a parcellation with the atlas region boundaries in white
# ---------------------------------------------------------------------------------------------------------------
def load_parcellation(path):
    """.npy (anat_*) or torch .pt (the other parcellations) -> int array (128, 225, 230) = left hemisphere, y cropped to 93:318"""
    if path.endswith('.npy'):
        return np.load(path).astype(np.int64)
    import torch
    a = torch.load(path, weights_only=False)
    return np.squeeze(a.numpy() if hasattr(a, 'numpy') else np.asarray(a)).astype(np.int64)


def atlas_of(name):
    """which atlas segmentation to draw the region boundaries from (anatsep290 and subcortex288 are STPT)"""
    for k in SEGFILE:
        if k in name.replace('anatsep', 'stpt').replace('subcortex288', 'stpt'):
            return k
    return 'stpt'


def outline(seg2d):
    """True where an atlas-region boundary runs (in-plane neighbours with a different label)"""
    e = np.zeros(seg2d.shape, bool)
    e[:-1, :] |= seg2d[:-1, :] != seg2d[1:, :]; e[:, :-1] |= seg2d[:, :-1] != seg2d[:, 1:]
    return e & ((seg2d > 0) | np.roll(seg2d > 0, 1, 0) | np.roll(seg2d > 0, 1, 1))


def show_parcellation(TABLE, name, n_slices=4):
    """sagittal / coronal / horizontal slices of one parcellation, with the atlas region boundaries in white.
    Only analysed parcels are shown (for anatsep290 this hides label 0, the cortex parcel that shares the background label)."""
    import nibabel as nib
    row = TABLE.set_index('parcellation').loc[name]
    parc = load_parcellation(ROOT1 + 'OUTPUTS/' + row['saved at'].split('OUTPUTS/', 1)[1])
    used = np.load(f'{RESDIR}/cache/{name}.npz', allow_pickle=True)['labels']         # parcels actually analysed (subsets, empty parcels removed)
    parc = np.where(np.isin(parc, used), parc, 0)
    seg = np.asarray(nib.load(SEGDIR + SEGFILE[atlas_of(name)]).dataobj); seg = seg[:seg.shape[0] // 2, 93:318, :].astype(np.int64)
    lut = np.zeros(parc.max() + 1, int); lut[used] = np.random.default_rng(0).permutation(len(used)) + 1   # shuffled colours: neighbours differ
    col = lut[parc]; cmap = plt.get_cmap('twilight').copy()
    occ = np.argwhere(parc > 0)
    # slice positions: n_slices evenly spaced between the 10th and 90th percentile of occupied voxels along each axis
    pos = [np.linspace(np.percentile(occ[:, k], 10), np.percentile(occ[:, k], 90), n_slices).astype(int) for k in range(3)]
    views = [('sagittal', 0, lambda a, i: a[i, :, :].T, 'A–P →', 'S ↑'), ('coronal', 1, lambda a, i: a[:, i, :].T, 'lateral ← → medial', 'S ↑'),
             ('horizontal', 2, lambda a, i: a[:, :, i].T, 'lateral ← → medial', 'A ↑')]
    fig, axes = plt.subplots(3, n_slices, figsize=(3.3 * n_slices, 9.5))
    for r_, (vname, axn, take, xl, yl) in enumerate(views):
        for c_, i in enumerate(pos[axn]):
            ax = axes[r_, c_]; im2 = take(col, i).astype(float); im2[im2 == 0] = -1
            ax.imshow(im2, cmap=cmap, vmin=0.5, vmax=len(used) + .5, origin='lower', interpolation='nearest')
            ed = take(seg, i); ov = np.zeros(ed.shape + (4,)); ov[outline(ed)] = [1, 1, 1, 0.9]
            ax.imshow(ov, origin='lower', interpolation='nearest')
            ax.set_title(f'{vname}, slice {i}', fontsize=8); ax.set_xticks([]); ax.set_yticks([])
            if c_ == 0: ax.set_ylabel(yl, fontsize=8)
            if r_ == 2 or c_ == 0: ax.set_xlabel(xl, fontsize=7)
    fig.suptitle(f"{name}: {len(used)} parcels | {row['coverage']} | respects region boundaries: {row['respects region boundaries']} "
                 f"(white = {atlas_of(name).upper()} atlas region boundaries)", fontsize=10)
    plt.tight_layout(); fig.savefig(f"{SUB['parcellation_checks']}/parcellation_check_{name}.png", dpi=150, bbox_inches='tight')
    return fig


# ---------------------------------------------------------------------------------------------------------------
# 3. Figures across parcellations (F1–F4)
# ---------------------------------------------------------------------------------------------------------------
def fig_F1(TABLE, sm):
    """F1: λ with its 95% CI for every parcellation, grouped as boundaries respected (used) / boundaries ignored /
    boundaries respected with pieces per region rounded down"""
    groups = [('anat', 'tab:red', 'boundaries respected (used)'), ('comparison: boundaries ignored', 'tab:grey', 'boundaries ignored (comparison)'),
              ('anat, rounded down', 'tab:blue', 'boundaries respected, pieces rounded down (comparison)')]
    T = TABLE.merge(sm[['lam', 'lam_lo', 'lam_hi']], left_on='parcellation', right_index=True)
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(T) + 1.2))
    for k, (_, r) in enumerate(T.iterrows()):
        col = dict((g, c) for g, c, _ in groups)[r['group']]
        ax.plot([r['lam_lo'], r['lam_hi']], [k, k], c=col, lw=2); ax.plot(r['lam'], k, 'o', c=col, ms=6 if r['parcellation'] == PRIMARY_ATLAS else 4,
                                                                   mec='k' if r['parcellation'] == PRIMARY_ATLAS else col)
    ax.set_yticks(range(len(T))); ax.set_yticklabels([f"{p}  ({c})" for p, c in zip(T.parcellation, T.coverage)], fontsize=7); ax.invert_yaxis()
    ax.axvline(sm.loc[PRIMARY_ATLAS, 'lam'], c='tab:red', ls='--', lw=.7)
    for g, c, lab in groups:
        ax.plot([], [], 'o-', c=c, label=lab)
    ax.legend(fontsize=7, loc='lower right'); ax.set_xlabel('λ (mm), 95% CI (marmoset × parcel bootstrap)')
    plt.tight_layout(); _save(fig, SUB['across_parcellations'], 'F1_lambda_all_parcellations')
    return fig


def fig_F2(sm):
    """F2: same atlas, region boundaries respected (anat_*) vs ignored (whole-brain k-means)"""
    pairs_ = [(f'anat_{a}{n}', f'{a}{n}') for a in ['stpt', 'bma', 'mbm', 'mbca'] for n in [300, 200] if f'anat_{a}{n}' in sm.index and f'{a}{n}' in sm.index]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for k, (an, ig) in enumerate(pairs_):
        for off, nm, c in [(-0.12, an, 'tab:red'), (0.12, ig, 'tab:grey')]:
            s = sm.loc[nm]; ax.errorbar(k + off, s['lam'], yerr=[[s['lam'] - s['lam_lo']], [s['lam_hi'] - s['lam']]], fmt='o', c=c, ms=4, capsize=2)
    ax.set_xticks(range(len(pairs_))); ax.set_xticklabels([ig.upper() for _, ig in pairs_], fontsize=8)
    ax.errorbar([], [], fmt='o', c='tab:red', label='boundaries respected'); ax.errorbar([], [], fmt='o', c='tab:grey', label='boundaries ignored')
    ax.set_ylabel('λ (mm)'); ax.legend(fontsize=8); ax.set_title('same atlas, region boundaries respected vs ignored', fontsize=10)
    plt.tight_layout(); _save(fig, SUB['across_parcellations'], 'F2_boundaries_respected_vs_ignored')
    return fig


def curve(name, nb=20):
    """recompute the primary CGE for one parcellation from its cache -> all pairs, the exp fit, and nb binned means
    (the λ printed in the legend comes from that parcellation's own run, sm; the fit here is only for drawing)"""
    d = dict(np.load(f'{RESDIR}/cache/{name}.npz', allow_pickle=True))
    C, _ = cg.cge_matrix(d['G'], d['vol'], **PRIM); dd, cc, _ = cg.pairs(C, cg.centroid_distances(d['comw']))
    A, lam, f0 = cg.fit_exp3(dd, cc); xs, ys, _, _ = cg.binned(dd, cc, nb)
    return dd, cc, A, lam, f0, xs, ys


def fig_F3(sm):
    """F3: whole brain vs cortex vs subcortex. 'dense' = parcellated on their own (anat_stpt_cortex300 /
    anat_stpt_subcortex300, 300 parcels each)"""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, c, lab in [(n_, c_, l_) for n_, c_, l_ in [(PRIMARY_ATLAS, 'k', 'whole brain'), ('anat_stpt_cortex300', 'tab:purple', 'cortex + hippocampus'), ('anat_stpt_subcortex300', 'tab:green', 'subcortex')] if n_ in sm.index]:
        dd, cc, A, lam, f0, xs, ys = curve(name); xx = np.linspace(dd.min(), dd.max(), 200); s = sm.loc[name]
        ax.plot(xs, ys, 'o', c=c, ms=4); ax.plot(xx, A * np.exp(-xx / lam) + f0, c=c, label=f"{lab} ({name}): λ = {s['lam']:.2f} [{s['lam_lo']:.2f}–{s['lam_hi']:.2f}] mm")
    ax.axhline(0, c='k', lw=.5); ax.set_xlabel('distance between parcels (mm)'); ax.set_ylabel('CGE (20 binned means; fits to all pairs)'); ax.legend(fontsize=7)
    plt.tight_layout(); _save(fig, SUB['across_parcellations'], 'F3_whole_cortex_subcortex')
    return fig


def fig_F4(TABLE):
    """F4: ΔQAIC of the decay models across boundary-respecting parcellations, from each run's T2_model_comparison.csv
    (section 6 of CGE_vs_distance.ipynb): AIC corrected for dependent pairs. Returns (fig, table of ΔQAIC)."""
    anat = [n for n in TABLE.parcellation if n.startswith('anat_') and os.path.exists(f'{RESDIR}/{n}/tables/T2_model_comparison.csv')]
    q = pd.DataFrame({n: pd.read_csv(f'{RESDIR}/{n}/tables/T2_model_comparison.csv').set_index('model')['dQAIC'] for n in anat}).T
    fig, ax = plt.subplots(figsize=(9, 3.6)); w = 0.27; x = np.arange(len(q))
    for k, (m, c, lab) in enumerate([('exp3', 'tab:red', 'exponential + offset'), ('strexp4', 'tab:orange', 'stretched exponential + offset'), ('pow3', 'tab:blue', 'power law + offset')]):
        ax.bar(x + (k - 1) * w, q[m], w, color=c, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(q.index, rotation=40, ha='right', fontsize=7); ax.set_ylabel('ΔQAIC (0 = best)'); ax.legend(fontsize=7)
    ax.set_title('model comparison accounting for dependent pairs (Gaussian, no-offset, log and linear forms are far worse)', fontsize=9)
    plt.tight_layout(); _save(fig, SUB['across_parcellations'], 'F4_model_comparison_QAIC')
    return fig, q


# ---------------------------------------------------------------------------------------------------------------
# 4. Figure 3 panels (primary parcellation)
# ---------------------------------------------------------------------------------------------------------------
# abbreviations of the region names of parcel_regions.csv (keys = the names there, without the part in brackets),
# drawn on the CGE matrices
SHORT = {'CEREBRAL CORTEX': 'CER', 'Hippocampal formation': 'HipF', 'THALAMUS': 'THAL', 'Caudate nucleus': 'Cd', 'Putamen': 'Pu',
         'Accumbens nucleus': 'Acb', 'Superiror colliculus/Inferior colliculus': 'SC/IC', 'Periaqueductal gray': 'PAG', 'Amygdala': 'AMG',
         'internal capsule': 'ic', 'Claustrum': 'Cl', 'Pontine nuclei': 'Pn', 'substantia nigra': 'SN', 'Globus pallidus': 'GP', 'Cerebellum': 'CB', 'Septum': 'SEP'}


def fig3():
    """Fig. 3 panels a–d (each png 300 dpi + svg) and the combined figure (png 250 dpi + svg).
    Panel a shows ALL pairs (negative CGE included), and λ comes from the primary definition (genes z-scored, no PCA)
    with a bootstrap CI.
    Everything comes from the primary run: results.json (A, λ, f0, CI, scaling, Lau) and the cached gene matrix /
    parcel geometry (to redraw the pairs and the CGE matrix). Returns (combined figure, dict of the printed numbers)."""
    out = SUB['fig3']
    R = json.load(open(f'{RESDIR}/{PRIMARY_ATLAS}/results.json'))
    d = dict(np.load(f'{RESDIR}/cache/{PRIMARY_ATLAS}.npz', allow_pickle=True))
    C, _ = cg.cge_matrix(d['G'], d['vol'], **PRIM); D = cg.centroid_distances(d['comw']); dd, cc, _ = cg.pairs(C, D)
    A, lam, f0 = R['primary']['A'], R['primary']['lam'], R['primary']['f0']; lo, hi = R['uncertainty']['twoway']['lam']['lo'], R['uncertainty']['twoway']['lam']['hi']
    xs, ys, _, _ = cg.binned(dd, cc, 20); xx = np.linspace(dd.min(), dd.max(), 300)
    # region of every analysed parcel (for the region ticks of panel d); parcels are in label order, i.e. region after region
    reg = pd.read_csv(f'{PARCDIR}/{PRIMARY_ATLAS}/parcel_regions.csv').set_index('label')['region_name'].str.split(' \\(').str[0]
    preg = reg.loc[d['labels']].values
    preg_s = np.array([SHORT.get(r, r) for r in preg])
    sc = R['scaling']; mouse = pd.DataFrame(sc['mouse']); human = sc['human']; lau = R['lau_exact']
    parc = np.load(f'{PARCDIR}/{PRIMARY_ATLAS}/parcellation.npy')

    def panel_a(ax):
        """all pairs (blue), 20 binned means (black), fit A·exp(−d/λ) + f0 to all pairs (red)"""
        ax.scatter(dd, cc, s=.15, c='tab:blue', alpha=.35, rasterized=True); ax.plot(xs, ys, 'ko', ms=4); ax.plot(xx, A * np.exp(-xx / lam) + f0, 'r--')
        ax.axhline(0, c='k', lw=.5); ax.set_xlabel('distance between brain parcels (mm)'); ax.set_ylabel('correlated gene expression')
        ax.text(.45, .88, f'λ = {lam:.2f} mm [{lo:.2f}–{hi:.2f}]', transform=ax.transAxes, color='r')

    def panel_b(ax):
        """λ against brain size: mouse ages and human (results.json -> scaling), marmoset primary and Lau-pipeline values"""
        ax.errorbar(mouse.d, mouse.lam, yerr=[mouse.lam - mouse.lo, mouse.hi - mouse.lam], fmt='o', c='0.3', ms=4, label='mouse (Lau et al. 2021)')
        ax.errorbar([human['d']], [human['lam']], yerr=[[human['lam'] - human['lo']], [human['hi'] - human['lam']]], fmt='s', c='0.3', ms=5, label='human cortex')
        ax.errorbar([sc['marmoset_primary']['d']], [lam], yerr=[[lam - lo], [hi - lam]], fmt='o', c='purple', ms=7, label='marmoset (this study)')
        ax.errorbar([sc['marmoset_primary']['d'] * 1.06], [lau['lam']], yerr=[[lau['lam'] - lau['lo']], [lau['hi'] - lau['lam']]], fmt='D', mfc='none', c='purple', ms=5,
                    label='marmoset, Lau et al. pipeline')
        xg = np.geomspace(3, 200, 200)
        # published scaling relations: power law λ = 0.0735 d^1.22 and proportional λ = 0.13 d (also in results.json -> scaling)
        ax.plot(xg, 0.0735 * xg ** 1.22, c='tab:blue', label='power law, $0.0735\\,d^{1.22}$'); ax.plot(xg, 0.13 * xg, ':', c='goldenrod', label='proportional, $0.13\\,d$')
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('maximum brain size, $d_{max}$ (mm)'); ax.set_ylabel('spatial correlation length, λ (mm)'); ax.legend(fontsize=6)

    def panel_c(ax1, ax2):
        """the primary parcellation: sagittal slice x = 64 and horizontal slice z = 150, shuffled colours"""
        rng_ = np.random.default_rng(0); lut = np.r_[0, rng_.permutation(parc.max()) + 1]
        ax1.imshow(lut[parc[64, :, :]].T, cmap='twilight', origin='lower', interpolation='nearest'); ax1.set_title('sagittal', fontsize=8); ax1.axis('off')
        ax2.imshow(lut[parc[:, :, 150]].T, cmap='twilight', origin='lower', interpolation='nearest'); ax2.set_title('horizontal', fontsize=8); ax2.axis('off')

    def panel_d(ax):
        """CGE matrix, parcels in label order (region after region); white lines = region boundaries, ticks = regions ≥ 4 parcels"""
        im = ax.imshow(C, cmap='jet', vmin=-1, vmax=1)
        bounds = [i for i in range(1, len(preg_s)) if preg_s[i] != preg_s[i - 1]]; starts, ends = [0] + bounds, bounds + [len(preg_s)]
        for b_ in bounds:
            ax.axhline(b_ - .5, c='w', lw=.4); ax.axvline(b_ - .5, c='w', lw=.4)
        mids = [(a + b) / 2 for a, b in zip(starts, ends) if b - a >= 4]
        ax.set_yticks(mids); ax.set_yticklabels([preg_s[int(m)] for m in mids], fontsize=6); ax.set_xticks([])
        plt.colorbar(im, ax=ax, fraction=.046, label='CGE')

    # each panel as its own file, then the combined figure (d and c in the top row, a and b below)
    for name, fn, size in [('Fig3a_cge_vs_distance', panel_a, (5, 4)), ('Fig3b_scaling', panel_b, (5, 4)), ('Fig3d_cge_matrix', panel_d, (5, 4.3))]:
        fig, ax = plt.subplots(figsize=size); fn(ax); plt.tight_layout()
        _save(fig, out, name, dpi=300); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(7, 3)); panel_c(*ax); plt.tight_layout(); _save(fig, out, 'Fig3c_parcellation', dpi=300); plt.close(fig)

    fig = plt.figure(figsize=(12, 9.5))
    gs = fig.add_gridspec(2, 3)
    panel_d(fig.add_subplot(gs[0, 0])); panel_c(fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]))
    panel_a(fig.add_subplot(gs[1, 0:2])); panel_b(fig.add_subplot(gs[1, 2]))
    for lab, (x_, y_) in zip('dcab', [(0.01, 0.97), (0.36, 0.97), (0.01, 0.48), (0.68, 0.48)]):
        fig.text(x_, y_, lab, fontsize=16, weight='bold')
    plt.tight_layout(); _save(fig, out, 'Fig3_combined', dpi=250)
    nums = dict(lam=lam, lo=lo, hi=hi, A=A, f0=f0, lau=lau)
    print(f"primary {PRIMARY_ATLAS}: λ = {lam:.3f} mm [{lo:.3f}–{hi:.3f}], A = {A:.3f}, f0 = {f0:.3f}; Lau pipeline {lau['lam']:.3f} [{lau['lo']:.3f}–{lau['hi']:.3f}]")
    print('Fig. 3 panels written to', out)
    return fig, nums


# ---------------------------------------------------------------------------------------------------------------
# 5. Copies of figures made elsewhere, so that VIS holds every figure
# ---------------------------------------------------------------------------------------------------------------
def copy_made_elsewhere():
    """S2–S10 of the primary run (made by CGE_vs_distance.ipynb, one per section) and the
    overview of the anat_* parcellations (made by make_anat_parcellations.ipynb). Copies only: the source files stay put."""
    n = 0
    for f in sorted(glob.glob(f'{RESDIR}/{PRIMARY_ATLAS}/figures/S*')):
        shutil.copy2(f, SUB['supplementary_anat_stpt300']); n += 1
    for f in ['overview_parcellations.png', 'overview_parcel_volumes.png']:
        if os.path.exists(f'{PARCDIR}/{f}'):
            shutil.copy2(f'{PARCDIR}/{f}', SUB['parcellation_checks']); n += 1
    print(f'copied {n} figures made elsewhere into {FIGDIR}')


def redraw_S6_S7():
    """S6_model_residuals and S7_sensitivity redrawn from the saved results with text as text (the notebook's own svg
    files, copied by copy_made_elsewhere(), draw text as paths). Same plotting code as CGE_vs_distance.ipynb
    (sections 6 and 7); written over the copies in supplementary_anat_stpt300/. The files in OUTPUTS stay untouched."""
    out = SUB['supplementary_anat_stpt300']
    d = dict(np.load(f'{RESDIR}/cache/{PRIMARY_ATLAS}.npz', allow_pickle=True))
    C, _ = cg.cge_matrix(d['G'], d['vol'], **PRIM); dd, cc, _ = cg.pairs(C, cg.centroid_distances(d['comw']))
    xs20, ys20, _, _ = cg.binned(dd, cc, 20)
    fig = plt.figure(figsize=(7, 3.2))
    for m, c_ in [('exp3', 'r'), ('strexp4', 'b'), ('pow3', 'g')]:
        plt.plot(xs20, ys20 - cg.fit_model(dd, cc, m)['f'](xs20), 'o-', c=c_, ms=3, label=cg.MODELS[m][4])
    plt.axhline(0, c='k', lw=.6); plt.xlabel('distance (mm)'); plt.ylabel('binned mean − model'); plt.legend(fontsize=7)
    plt.title('residuals of the 20 binned means'); plt.tight_layout()
    _save(fig, out, 'S6_model_residuals', bbox_inches='tight', facecolor='white'); plt.close(fig)
    T3 = pd.read_csv(f'{RESDIR}/{PRIMARY_ATLAS}/tables/T3_sensitivity.csv')
    lam = json.load(open(f'{RESDIR}/{PRIMARY_ATLAS}/results.json'))['primary']['lam']
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(T3) + 1))
    yv = np.arange(len(T3))
    ax.hlines(yv, T3.lam_lo, T3.lam_hi, color='grey'); ax.plot(T3.lam, yv, 'ko', ms=4)
    ax.plot(T3.lam[0], 0, 'ro', ms=7); ax.axvline(lam, c='r', ls='--', lw=.8)
    ax.set_yticks(yv); ax.set_yticklabels(T3.label, fontsize=7); ax.invert_yaxis(); ax.set_xscale('log')
    ax.set_xlabel('λ (mm), 95% two-way bootstrap CI (log scale)'); plt.tight_layout()
    _save(fig, out, 'S7_sensitivity', bbox_inches='tight', facecolor='white'); plt.close(fig)
    print('S6_model_residuals, S7_sensitivity redrawn (text as text) in', out)


# names accepted by --only, in the order in which main() makes them
PARTS = ['table', 'checks', 'F1', 'F2', 'F3', 'F4', 'fig3', 'copy', 'S6S7']


def main(parts=PARTS, show=(PRIMARY_ATLAS, 'stpt300')):
    """Make the parts named in `parts` (see PARTS) without opening windows (Agg backend). The summary table is always
    rebuilt first, because the other parts use it. `show` = the parcellations drawn by the 'checks' part."""
    matplotlib.use('Agg')
    _dirs()
    TABLE, sm = build_table()
    figs = []
    if 'table' in parts: figs.append(table_readme_and_image(TABLE))
    if 'checks' in parts: figs += [show_parcellation(TABLE, n) for n in show]
    if 'F1' in parts: figs.append(fig_F1(TABLE, sm))
    if 'F2' in parts: figs.append(fig_F2(sm))
    if 'F3' in parts: figs.append(fig_F3(sm))
    if 'F4' in parts: figs.append(fig_F4(TABLE)[0])
    if 'fig3' in parts: figs.append(fig3()[0])
    if 'copy' in parts: copy_made_elsewhere()
    if 'S6S7' in parts: redraw_S6_S7()
    for f in figs:
        plt.close(f)
    print('figures in', FIGDIR, '| tables in', SUMDIR)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', default=','.join(PARTS), help='comma-separated parts: ' + ','.join(PARTS))
    a = ap.parse_args()
    main([p.strip() for p in a.only.split(',')])

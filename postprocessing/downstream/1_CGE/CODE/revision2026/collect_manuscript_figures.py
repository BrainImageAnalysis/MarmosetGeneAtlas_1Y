"""Copy the CGE figures that the manuscript uses into ONE folder, named as the tex expects.

    VIS/FOR_MANUSCRIPT/            upload these to Overleaf figs/cge_v2/ (png, plus svg where one exists)
    VIS/FOR_MANUSCRIPT/alternatives/  same figures in the layout of the earlier manuscript (not used by the tex yet)

The files are COPIES of figures made by make_figures_v2.py, make_figures_original_layout.py and the analysis notebook
(sources listed in FIGURES below and in VIS/FOR_MANUSCRIPT/README.md). Rerun this script after remaking any of them:
    cd 1_CGE/CODE/revision2026 && ~/.venvs/shimogori-cge/bin/python collect_manuscript_figures.py
"""
import os, shutil, filecmp

HERE = os.path.dirname(os.path.abspath(__file__))
VIS = os.path.normpath(os.path.join(HERE, '..', '..', 'VIS'))
SRC = os.path.join(VIS, 'REVISION2026_v2_fullvox_ninit5')
DST = os.path.join(VIS, 'FOR_MANUSCRIPT')

# (name in the tex: figs/cge_v2/<name>.png, tex label, source without extension relative to SRC)
FIGURES = [
    ('figure_CGE_v3',                  'fig:lambda_vis (main Fig. 3, panels a-e; layout of the submitted figure)', 'original_layout/Fig3_submitted_layout'),
    ('figure_CGE_v2',                  'not used (commented out in the tex): earlier four-panel Fig. 3', 'fig3/Fig3_combined'),
    ('supp_parcellation_anat_stpt300', 'fig:cge_parcellation, top',                       'parcellation_checks/parcellation_check_anat_stpt300'),
    ('supp_parcellation_stpt300',      'fig:cge_parcellation, bottom',                    'parcellation_checks/parcellation_check_stpt300'),
    ('supp_cge_sensitivity',           'fig:cge_sensitivity',                             'supplementary_anat_stpt300/S7_sensitivity'),
    ('supp_cge_all_parcellations',     'fig:cge_all_parcellations',                       'across_parcellations/F1_lambda_all_parcellations'),
    ('supp_cge_boundaries',            'fig:cge_boundaries',                              'across_parcellations/F2_boundaries_respected_vs_ignored'),
    ('supp_cge_cortex_subcortex',      'fig:cge_cortex_subcortex',                        'across_parcellations/F3_whole_cortex_subcortex'),
    ('supp_cge_models_qaic',           'fig:cge_models, top',                             'across_parcellations/F4_model_comparison_QAIC'),
    ('supp_cge_model_residuals',       'fig:cge_models, bottom',                          'supplementary_anat_stpt300/S6_model_residuals'),
]
ALTERNATIVES = [
    ('Fig3_submitted_layout', 'main Fig. 3 in the arrangement, proportions and colours of the submitted figure (submitted_figure_WHOLEBRAIN2.svg)', 'original_layout/Fig3_submitted_layout'),
    ('Fig3_original_layout', 'main Fig. 3 in the earlier a-f layout (matrix, masks, CGE vs distance, scaling, PC maps)', 'original_layout/Fig3_original_layout'),
    ('Fig_cortex_only',      'cortex + HipF only, earlier layout',                                                     'original_layout/Fig_cortex_only'),
    ('Fig_subcortex_only',   'subcortex only, earlier layout',                                                         'original_layout/Fig_subcortex_only'),
]


def copy(items, dst):
    os.makedirs(dst, exist_ok=True)
    rows = []
    for name, label, src in items:
        for ext in ('png', 'svg'):
            s, d = os.path.join(SRC, f'{src}.{ext}'), os.path.join(dst, f'{name}.{ext}')
            if not os.path.exists(s):
                if ext == 'svg':      # parcellation checks are png only
                    continue
                raise FileNotFoundError(s)
            if not (os.path.exists(d) and filecmp.cmp(s, d, shallow=False)):
                # an svg saved by Inkscape holds hand edits: never replace it; write the new version next to it
                if ext == 'svg' and os.path.exists(d) and 'inkscape:version' in open(d).read(3000):
                    d = os.path.join(dst, f'{name}_regenerated.svg')
                    print(f'{name}.svg was edited in Inkscape: left as it is; new version written to', os.path.basename(d))
                shutil.copy2(s, d)
        rows.append(f'| `{name}.png/.svg` | {label} | `REVISION2026_v2_fullvox_ninit5/{src}` |')
    return rows


def main():
    rows = copy(FIGURES, DST)
    alt = copy(ALTERNATIVES, os.path.join(DST, 'alternatives'))
    readme = '\n'.join([
        '# Figures for the manuscript (CGE): USE THESE',
        '',
        'Written by `CODE/revision2026/collect_manuscript_figures.py`. File names are the ones in',
        '`revision2026/sn-article_CGE_revision_draft.tex` (`figs/cge_v2/<name>.png`): upload this folder to Overleaf',
        '`figs/cge_v2/`. Every file is a copy; the source (under `VIS/`) is in the last column, and',
        '`VIS/REVISION2026_v2_fullvox_ninit5/README.md` says which code made it. Data: full-voxel / n_init = 5 run,',
        'primary `anat_stpt300`, λ = 3.08 mm [2.62–3.78].',
        '',
        '| file | figure in the tex | copied from |',
        '|---|---|---|',
        *rows,
        '',
        '## alternatives/: earlier-manuscript layout (not referenced by the tex)',
        'Print size (183 mm wide), Arial 6–8 pt, lines 0.5–1.5 pt. To use the a–f Fig. 3 instead of `figure_CGE_v2`,',
        'the Fig. 3 caption has to be rewritten for its panels.',
        '',
        '| file | content | copied from |',
        '|---|---|---|',
        *alt,
        '',
    ])
    with open(os.path.join(DST, 'README.md'), 'w') as f:
        f.write(readme)
    print(f'{len(FIGURES)} figures + {len(ALTERNATIVES)} alternatives -> {DST}')


if __name__ == '__main__':
    main()

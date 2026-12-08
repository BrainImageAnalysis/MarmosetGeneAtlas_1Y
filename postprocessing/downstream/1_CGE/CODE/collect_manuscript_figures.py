"""Copy the CGE figures that the manuscript uses into ONE folder, under the file names used for the manuscript.

    VIS/FOR_MANUSCRIPT/               the manuscript figures (png, plus svg where one exists)
    VIS/FOR_MANUSCRIPT/alternatives/  the print-layout figures of make_figures_print_layout.py (not used by the manuscript)

The files are COPIES of figures made by make_figures.py, make_figures_print_layout.py and the analysis notebook
(sources listed in FIGURES below and in VIS/FOR_MANUSCRIPT/README.md). Rerun this script after remaking any of them:
    cd 1_CGE/CODE && python collect_manuscript_figures.py

Reads:  VIS/onestack/<source>.png and .svg (SRC; the sources are the third entry of each row of FIGURES / ALTERNATIVES)
Writes: the copies, and VIS/FOR_MANUSCRIPT/README.md (table of file name, figure label and source)
"""
import os, shutil, filecmp

HERE = os.path.dirname(os.path.abspath(__file__))
VIS = os.path.normpath(os.path.join(HERE, '..', 'VIS'))
SRC = os.path.join(VIS, 'onestack')        # figures of run_all.sh (CGE_FIGDIR in make_figures.py)
DST = os.path.join(VIS, 'FOR_MANUSCRIPT')

# (file name in VIS/FOR_MANUSCRIPT, tex label, source without extension relative to SRC)
FIGURES = [
    ('figure_CGE',                     'fig:lambda_vis (main Fig. 3, panels a-e)',        'print_layout/Fig3_distance_first'),
    ('figure_CGE_four_panel',          'not used by the manuscript: four-panel Fig. 3',   'fig3/Fig3_combined'),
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
    ('Fig3_distance_first', 'main Fig. 3, a-e layout (CGE vs distance, scaling, masks, matrix, PC maps in one row)',   'print_layout/Fig3_distance_first'),
    ('Fig3_matrix_first',   'main Fig. 3, a-f layout (matrix, masks, CGE vs distance, scaling, PC maps)',              'print_layout/Fig3_matrix_first'),
    ('Fig_cortex_only',     'cortex + HipF only (matrix, CGE vs distance, PC maps)',                                   'print_layout/Fig_cortex_only'),
    ('Fig_subcortex_only',  'subcortex only (matrix, CGE vs distance, PC maps)',                                       'print_layout/Fig_subcortex_only'),
]


def copy(items, dst):
    """Copy the png and svg of every (name, label, source) in `items` from SRC into `dst` as <name>.png / .svg.
    A missing png is an error; a missing svg is skipped. A file that is already identical is not copied again.
    Returns one markdown table row per item for the README."""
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
        rows.append(f'| `{name}.png/.svg` | {label} | `onestack/{src}` |')
    return rows


def main():
    """Copy FIGURES and ALTERNATIVES and write VIS/FOR_MANUSCRIPT/README.md."""
    rows = copy(FIGURES, DST)
    alt = copy(ALTERNATIVES, os.path.join(DST, 'alternatives'))
    readme = '\n'.join([
        '# Figures for the manuscript (CGE): USE THESE',
        '',
        'Written by `CODE/collect_manuscript_figures.py`. File names are the ones used for the',
        'manuscript figures.',
        'Every file is a copy; the source (under `VIS/`) is in the last column.',
        'Data: the run with one ISH stack per gene (`OUTPUTS/onestack`), primary `anat_stpt300`.',
        '',
        '| file | figure in the tex | copied from |',
        '|---|---|---|',
        *rows,
        '',
        '## alternatives/: print-layout figures (not referenced by the manuscript)',
        'Print size (183 mm wide), Arial 6–8 pt, lines 0.5–1.5 pt. To use the a–f Fig. 3 instead of `figure_CGE`,',
        'the Fig. 3 caption has to be written for its panels.',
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

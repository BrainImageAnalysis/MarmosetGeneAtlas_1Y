#!/bin/bash
# Full CGE run: one ISH stack per gene (cge_gene_exclusions_onestack.txt), d_max = A-P extent.
# Outputs: OUTPUTS/onestack/ and VIS/onestack/; the parcellations and gene matrices are in
# OUTPUTS/fullvox_ninit5/parcellations/ (made in step A if they are missing, otherwise read only).
# Nothing in VIS/FOR_MANUSCRIPT is written.
#
# Usage: bash run_all.sh        (no arguments)
# Needs the environment ~/.venvs/shimogori-cge with the Jupyter kernel shimogori-cge (bash env/setup_env.sh), and the
# input files listed in make_anat_parcellations.py and in the DATASETS cell of CGE_vs_distance.ipynb.
# Steps, in this order (set -e: the script stops at the first step that fails):
#   A         make_anat_parcellations.py       the anat_* parcellations and their gene matrices
#                                              -> OUTPUTS/fullvox_ninit5/parcellations/ (existing ones are kept)
#   B1        run_cge_vs_distance.py --atlas anat_stpt300 --reparc
#                                              CGE_vs_distance.ipynb for the primary parcellation, with its section 9
#                                              (re-parcellation from voxels) -> OUTPUTS/onestack/anat_stpt300/
#   B2        run_cge_vs_distance.py --atlas all
#                                              the same notebook for every other registered parcellation
#                                              -> OUTPUTS/onestack/<atlas>/ and OUTPUTS/onestack/summary_all_atlases.csv
#             In B1 and B2 a parcellation that already has OUTPUTS/onestack/<atlas>/results.json is skipped.
#   C1        CGE_connectivity_sensitivity.ipynb
#                                              lambda without the parcels that are split into pieces; results and the
#                                              executed notebook -> OUTPUTS/onestack/connectivity_sensitivity/
#   figures   make_figures.py                  summary table -> OUTPUTS/onestack/summary/; F1-F4, Fig. 3 panels, parcellation
#                                              checks and copies of the primary run's figures -> VIS/onestack/
#             export_parcellations_nifti.py    every parcellation as NIfTI -> OUTPUTS/onestack/parcellations/nifti/
#             make_figures_print_layout.py     print-size figures -> VIS/onestack/print_layout/; PC scores and loadings
#                                              -> OUTPUTS/onestack/pc_maps/
#             make_model_figures.py            decay-model figures -> VIS/onestack/model_comparison/
#             Fig3_print_layout.ipynb          Fig. 3 in the layout chosen in the notebook, written by the notebook under
#                                              VIS/onestack/; executed copy -> VIS/onestack/print_layout/Fig3_print_layout_executed.ipynb
set -e
cd "$(dirname "$0")"
# python and jupyter of the environment made by env/setup_env.sh; set PY and JUP to use another one
PY=${PY:-$HOME/.venvs/shimogori-cge/bin/python}
JUP=${JUP:-$HOME/.venvs/shimogori-cge/bin/jupyter}
RES=../OUTPUTS/onestack
echo "== start $(date)"
echo "== A parcellations and gene matrices (existing ones are kept)"; $PY make_anat_parcellations.py
echo "== B1 primary (with section 9 re-parcellation)"; $PY run_cge_vs_distance.py --atlas anat_stpt300 --reparc
echo "== B2 all other parcellations $(date)";            $PY run_cge_vs_distance.py --atlas all
echo "== C1 connectivity sensitivity $(date)"
mkdir -p $RES/connectivity_sensitivity
$JUP nbconvert --to notebook --execute --output-dir $RES/connectivity_sensitivity --ExecutePreprocessor.timeout=21600 \
     --ExecutePreprocessor.kernel_name=shimogori-cge CGE_connectivity_sensitivity.ipynb
echo "== figures $(date)"
$PY make_figures.py
$PY export_parcellations_nifti.py
$PY make_figures_print_layout.py
$PY "make_model_figures.py"
# Fig. 3 (distance-first layout) from Fig3_print_layout.ipynb WITHOUT its last cell (the copy into VIS/FOR_MANUSCRIPT/alternatives)
$PY - <<'PYEOF'
import nbformat, os
from nbclient import NotebookClient
nb = nbformat.read('Fig3_print_layout.ipynb', as_version=4)
nb.cells = [c for c in nb.cells if 'FOR_MANUSCRIPT' not in c.source]
NotebookClient(nb, timeout=3600, kernel_name='shimogori-cge', resources={'metadata': {'path': os.getcwd()}}).execute()
out = '../VIS/onestack/print_layout'; os.makedirs(out, exist_ok=True)
nbformat.write(nb, out + '/Fig3_print_layout_executed.ipynb')
PYEOF
echo "== done $(date)"

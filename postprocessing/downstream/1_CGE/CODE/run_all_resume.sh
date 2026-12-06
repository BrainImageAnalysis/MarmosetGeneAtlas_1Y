#!/bin/bash
# Second part of the CGE run (see run_all.sh): the anatsep290 and subcortex288 parcellations, then every later step.
# Inputs (parcellations, gene matrices) are read only. Outputs: OUTPUTS/onestack/ and VIS/onestack/.
# Nothing in OUTPUTS/fullvox_ninit5, VIS/fullvox_ninit5 or VIS/FOR_MANUSCRIPT is written.
#
# Usage: bash run_all_resume.sh (no arguments; same environment and inputs as run_all.sh)
# Steps, in this order (set -e: the script stops at the first step that fails):
#             run_cge_vs_distance.py --atlas anatsep290 --overwrite
#                                              CGE_vs_distance.ipynb for anatsep290; existing results are replaced
#             run_cge_vs_distance.py --atlas subcortex288
#                                              the same for subcortex288; skipped if it already has results.json
#                                              -> OUTPUTS/onestack/<atlas>/ and OUTPUTS/onestack/summary_all_atlases.csv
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
PY=~/.venvs/shimogori-cge/bin/python
JUP=~/.venvs/shimogori-cge/bin/jupyter
RES=../OUTPUTS/onestack
echo "== start resume $(date)"
$PY run_cge_vs_distance.py --atlas anatsep290 --overwrite
$PY run_cge_vs_distance.py --atlas subcortex288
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

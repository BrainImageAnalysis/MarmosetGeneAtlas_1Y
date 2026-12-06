#!/bin/bash
# Full CGE run: one ISH stack per gene (cge_gene_exclusions_onestack.txt), d_max = A-P extent.
# Inputs (parcellations, gene matrices) are read only. Outputs: OUTPUTS/onestack/ and VIS/onestack/.
# Nothing in OUTPUTS/fullvox_ninit5, VIS/fullvox_ninit5 or VIS/FOR_MANUSCRIPT is written.
set -e
cd "$(dirname "$0")"
PY=~/.venvs/shimogori-cge/bin/python
JUP=~/.venvs/shimogori-cge/bin/jupyter
RES=../OUTPUTS/onestack
echo "== start $(date)"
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

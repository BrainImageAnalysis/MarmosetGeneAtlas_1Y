#!/bin/bash
# 2026-11-26: full CGE rerun, v3 = one ISH stack per gene (cge_gene_exclusions_onestack.txt) and d_max = A-P extent.
# Inputs (parcellations, gene matrices) are the v2 files, read only. Outputs: OUTPUTS/REVISION2026_v3_onestack/ and
# VIS/REVISION2026_v3_onestack/. Nothing in the v2 folders or VIS/FOR_MANUSCRIPT is written.
set -e
cd "$(dirname "$0")"
PY=~/.venvs/shimogori-cge/bin/python
JUP=~/.venvs/shimogori-cge/bin/jupyter
V3=../../OUTPUTS/REVISION2026_v3_onestack
# resume after the v1-consistency assert stopped anatsep290 (assert now only applies when no genes are excluded)
echo "== start resume $(date)"
$PY run_revision2026_v2.py --atlas anatsep290 --overwrite
$PY run_revision2026_v2.py --atlas subcortex288
echo "== C1 connectivity sensitivity $(date)"
mkdir -p $V3/connectivity_sensitivity
$JUP nbconvert --to notebook --execute --output-dir $V3/connectivity_sensitivity --ExecutePreprocessor.timeout=21600 \
     --ExecutePreprocessor.kernel_name=shimogori-cge CGE_connectivity_sensitivity.ipynb
echo "== figures $(date)"
$PY make_figures_v2.py
$PY export_parcellations_nifti.py
$PY make_figures_original_layout.py
$PY "make_model_figures_2026-11-25.py"
# Fig. 3 (submitted layout) from Fig3_original_layout.ipynb WITHOUT its last cell (the copy into VIS/FOR_MANUSCRIPT/alternatives)
$PY - <<'PYEOF'
import nbformat, os
from nbclient import NotebookClient
nb = nbformat.read('Fig3_original_layout.ipynb', as_version=4)
nb.cells = [c for c in nb.cells if 'FOR_MANUSCRIPT' not in c.source]
NotebookClient(nb, timeout=3600, kernel_name='shimogori-cge', resources={'metadata': {'path': os.getcwd()}}).execute()
out = '../../VIS/REVISION2026_v3_onestack/original_layout'; os.makedirs(out, exist_ok=True)
nbformat.write(nb, out + '/Fig3_original_layout_executed.ipynb')
PYEOF
echo "== done $(date)"

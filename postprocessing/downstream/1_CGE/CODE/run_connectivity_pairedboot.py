"""Runs CGE_connectivity_sensitivity.ipynb with the paired two-way bootstrap switched on (B = 100,000).

The notebook is read, three settings in its settings cell (cell index 2: RUN_PAIRED_BOOTSTRAP, BOOTSTRAP_REPLICATES
and REPORT) are replaced in memory, and it is executed with the kernel shimogori-cge. The notebook file is not changed.
Results go to OUTPUTS/onestack/connectivity_sensitivity_pairedboot_B100000 (the run without bootstrap writes to connectivity_sensitivity/),
together with the executed notebook, CGE_connectivity_sensitivity_pairedboot_executed.ipynb.
Run from this folder (CODE):  ~/.venvs/shimogori-cge/bin/python run_connectivity_pairedboot.py
"""
import nbformat, os
from nbclient import NotebookClient
nb = nbformat.read('CGE_connectivity_sensitivity.ipynb', as_version=4)
c = nb.cells[2]
for o, n in [("RUN_PAIRED_BOOTSTRAP = False", "RUN_PAIRED_BOOTSTRAP = True"),
             ("BOOTSTRAP_REPLICATES = 1000\n", "BOOTSTRAP_REPLICATES = 100000\n"),
             ("REPORT = OUTPUTS / 'connectivity_sensitivity'", "REPORT = OUTPUTS / 'connectivity_sensitivity_pairedboot_B100000'")]:
    assert c.source.count(o) == 1, o          # each setting must occur exactly once in the cell
    c.source = c.source.replace(o, n)
NotebookClient(nb, timeout=6 * 3600, kernel_name='shimogori-cge', resources={'metadata': {'path': os.getcwd()}}).execute()
out = '../OUTPUTS/onestack/connectivity_sensitivity_pairedboot_B100000'
os.makedirs(out, exist_ok=True)
nbformat.write(nb, out + '/CGE_connectivity_sensitivity_pairedboot_executed.ipynb')
print('done')

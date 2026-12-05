# 2026-11-26: CGE_connectivity_sensitivity.ipynb with the paired two-way bootstrap switched on (B = 100,000; the 2026-11-26 run used this B),
# written to OUTPUTS/REVISION2026_v3_onestack/connectivity_sensitivity_pairedboot_B100000 (the run without bootstrap stays in connectivity_sensitivity/)
import nbformat, os
from nbclient import NotebookClient
nb = nbformat.read('CGE_connectivity_sensitivity.ipynb', as_version=4)
c = nb.cells[2]
for o, n in [("RUN_PAIRED_BOOTSTRAP = False", "RUN_PAIRED_BOOTSTRAP = True"),
             ("BOOTSTRAP_REPLICATES = 1000\n", "BOOTSTRAP_REPLICATES = 100000\n"),
             ("REPORT = OUTPUTS / 'connectivity_sensitivity'", "REPORT = OUTPUTS / 'connectivity_sensitivity_pairedboot_B100000'")]:
    assert c.source.count(o) == 1, o
    c.source = c.source.replace(o, n)
NotebookClient(nb, timeout=6 * 3600, kernel_name='shimogori-cge', resources={'metadata': {'path': os.getcwd()}}).execute()
out = '../../OUTPUTS/REVISION2026_v3_onestack/connectivity_sensitivity_pairedboot_B100000'
os.makedirs(out, exist_ok=True)
nbformat.write(nb, out + '/CGE_connectivity_sensitivity_pairedboot_executed.ipynb')
print('done')

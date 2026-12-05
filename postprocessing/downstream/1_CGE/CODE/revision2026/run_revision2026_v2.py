# REVISED runner: versioned outputs for the full-voxel, n_init=5 reference parcellations.
"""
run_revision2026_v2.py -- run CGE_revision2026_v2.ipynb for one or more parcellations (2026-11-13).

The notebook is the single source of the analysis; this script only executes it once per parcellation
(environment variable CGE_ATLAS), saves the executed copy into that parcellation's output folder and
collects a summary table over all parcellations that have been run.

usage (kernel/venv: ~/.venvs/shimogori-cge, see env/setup_env.sh):
    ~/.venvs/shimogori-cge/bin/python run_revision2026_v2.py --atlas anatsep290 stpt300
    ~/.venvs/shimogori-cge/bin/python run_revision2026_v2.py --atlas all          # every registered parcellation
    options: --fast (fewer bootstrap replicates), --overwrite (replace an existing run), --reparc (force section 9)
             --summary-only (just rebuild summary_all_atlases.csv)

outputs: 1_CGE/OUTPUTS/REVISION2026_v2_fullvox_ninit5/<atlas>/  (+ CGE_revision2026_v2_<atlas>.ipynb, the executed notebook)
         1_CGE/OUTPUTS/REVISION2026_v2_fullvox_ninit5/summary_all_atlases.csv
"""
import os, sys, json, glob, argparse, time
import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, 'CGE_revision2026_v2.ipynb')
OUTV2 = os.environ.get('CGE_OUTV2', os.path.normpath(os.path.join(HERE, '../../OUTPUTS/REVISION2026_v3_onestack')))   # (2026-11-26) v3 = one stack per gene; v2 kept
ALL = ['anat_stpt300', 'anat_stpt200', 'anat_bma300', 'anat_bma200', 'anat_mbm300', 'anat_mbm200', 'anat_mbca300', 'anat_mbca200',
       'anat_stpt300_cortex', 'anat_stpt300_subcortex', 'anat_stpt_subcortex300', 'anat_stpt_cortex300',  # boundaries respected (used)
       'stpt300', 'stpt200', 'bma300', 'bma200', 'mbm300', 'mbm200', 'mbca300', 'mbca200',  # comparison: region boundaries ignored
       'anatsep290', 'subcortex288']                                                       # previous version


def run(atlas, fast, overwrite, reparc):
    out = os.path.join(OUTV2, atlas)
    if os.path.exists(os.path.join(out, 'results.json')) and not overwrite:
        print(f'[skip] {atlas}: results exist (use --overwrite)'); return
    os.environ.update(CGE_ATLAS=atlas, CGE_FAST='1' if fast else '0', CGE_OVERWRITE='1' if overwrite else '0')
    # Expensive all-voxel / 5-start re-parcellation sensitivity is OPT-IN.
    # Explicitly set 0: deleting CGE_REPARC would trigger the notebook default.
    os.environ['CGE_REPARC'] = '1' if reparc else '0'
    nb = nbformat.read(NB, as_version=4)
    t = time.time()
    # timeout = longest allowed cell, in s: 6 h, so section 9 (~1 h with 8 jobs) never hits it
    NotebookClient(nb, timeout=21600, kernel_name='shimogori-cge', resources={'metadata': {'path': HERE}}).execute()
    os.makedirs(out, exist_ok=True)
    nbformat.write(nb, os.path.join(out, f'CGE_revision2026_v2_{atlas}.ipynb'))
    print(f'[done] {atlas} in {time.time() - t:.0f} s')


def summary():
    rows = []
    for f in sorted(glob.glob(os.path.join(OUTV2, '*', 'results.json'))):
        r = json.load(open(f))
        if 'summary' in r:
            rows.append(dict(r['summary'], description=r.get('description', ''), run_date=r.get('run_date', ''), fast=r.get('fast')))
    if rows:
        import csv
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(OUTV2, 'summary_all_atlases.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]
        for r in rows:
            print(f"{r['atlas']:22s} lambda {r['lam']:.3f} [{r['lam_lo']:.3f}-{r['lam_hi']:.3f}]  Lau-exact {r['lam_lau_exact']:.3f}  "
                  f"({r['n_parcels']} parcels, d_max {r['dmax_mm']:.1f} mm)")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--atlas', nargs='+', default=['anat_stpt300'])
    ap.add_argument('--fast', action='store_true')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--reparc', action='store_true')       # also run section 9 (re-parcellation from voxels, ~1 h)
    ap.add_argument('--summary-only', action='store_true')
    a = ap.parse_args()
    if not a.summary_only:
        for atlas in (ALL if a.atlas == ['all'] else a.atlas):
            run(atlas, a.fast, a.overwrite, a.reparc)
    summary()

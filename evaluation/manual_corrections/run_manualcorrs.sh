#!/bin/bash
# Full rerun (2D states 0,1,3 + channels -> segmentation -> BMCR) of IDH3A (R08_0678/10_gene) and ATP2C1 (R08_0678/04_gene)
# for one input variant, to compare registration with vs without the manual slice corrections.
#   nomanualcorrs   = every hand-edited slice rebuilt from its original PNG (input_fixes_nomanualcorrs.csv)
#   withmanualcorrs = exact copy of ISH_reg_pipeline_data (the published input, edits kept; input_fixes_none.csv)
# Usage (from this folder, shimogori env active):  bash run_manualcorrs.sh nomanualcorrs 16
#   $1  input variant (nomanualcorrs | withmanualcorrs); it selects the rerun root
#       <SHIMO_MNT>/ISH_reg_pipeline_rerun_noslurm/rerun_noslurm_<variant>/ (exported as SHIMO_RERUN_ROOT; SHIMO_MNT is
#       the folder that holds the data folders, default ~/projects_mnt/)
#   $2  number of parallel 2D registration jobs (default 16)
# Inputs must already be prepared (rerun_2d.py prepare ... --root <ROOT>). Nothing is written to PROCESSED.
# The SyN state runs with a gradient step of 0.01, the value of this comparison (ISH_SYN_STEP; the default of the
# registration code is 0.05). Set ISH_SYN_STEP before the call to use another value.
#
# Steps, in this order, for each of the two compartments:
#   1. rerun_2d.py register   2D registration of every slice to the backlit: state 0 (affine initialisation), state 1
#                             (affine) and state 3 (SyN); --channels then applies the state 3 transform to the R, G and
#                             B images and builds the RGB slices. --resume runs only the slices without output.
#   2. rerun_2d.py compare    for each state, compares the registered slices with the published ones and writes a CSV in
#                             the state folder (only the last output line is logged).
#   3. map2BMCR_rerun.py      maps the registered RGB gene image to the BMCR template with the INR warp of the same
#                             marmoset -> out/<cmp>/3D/img3D_BMCR.nii.gz (skipped if the file exists).
#   4. rerun_seg.py run       inference with the 50 models on the state 3 RGB slices, average of the model outputs,
#                             subject-space stack, and mapping of the expression map to the BMCR template
#                             -> out_seg/<cmp>/models/, prob/ and 3D/.
#   5. rerun_seg.py compare   compares every stage with the published files and writes a CSV in out_seg/<cmp>/ (only
#                             the last 8 output lines are logged).
# The output of all steps, without the lines that contain "Warning", is shown and appended to
# run_manualcorrs_<variant>_<date>.log in this folder.
set -u
V=$1; JOBS=${2:-16}
cd "$(dirname "$0")"
export ISH_SYN_STEP=${ISH_SYN_STEP:-0.01}
export SHIMO_RERUN_ROOT=${SHIMO_MNT:-$HOME/projects_mnt/}ISH_reg_pipeline_rerun_noslurm/rerun_noslurm_$V/
R=$SHIMO_RERUN_ROOT; MID=R08_0678
LOG=run_manualcorrs_${V}_$(date +%Y%m%d).log
for C in 10_gene 04_gene; do
  {
  echo "=== $(date) $V $MID/$C: 2D register"
  python rerun_2d.py register --mid $MID --cmp $C --root $R --states 0,1,3 --channels --jobs $JOBS --threads 4 --resume
  for s in 0 1 3; do python rerun_2d.py compare --mid $MID --cmp $C --root $R --state $s | tail -1; done
  echo "=== $(date) $V $MID/$C: 3D B (gene image -> BMCR)"
  mkdir -p $R/$MID/out/$C/3D
  [ -e $R/$MID/out/$C/3D/img3D_BMCR.nii.gz ] || \
    python map2BMCR_rerun.py --mid $MID --gene $C --RGB --mid_backlit same --output_file $R/$MID/out/$C/3D/img3D_BMCR.nii.gz
  echo "=== $(date) $V $MID/$C: 3D A (segmentation -> BMCR)"
  python rerun_seg.py run --mid $MID --cmp $C --root $R
  python rerun_seg.py compare --mid $MID --cmp $C --root $R | tail -8
  echo "=== $(date) $V $MID/$C: done"
  } 2>&1 | grep -v Warning | tee -a $LOG
done

#!/bin/bash
# Full rerun (2D states 0,1,3 + channels -> segmentation -> BMCR) of IDH3A (R08_0678/10_gene) and ATP2C1 (R08_0678/04_gene)
# for one input variant, to compare registration with vs without the manual slice corrections (2026-11-20).
#   nomanualcorrs   = every hand-edited slice rebuilt from its original PNG (input_fixes_nomanualcorrs.csv)
#   withmanualcorrs = exact copy of ISH_reg_pipeline_data (the published input, edits kept; input_fixes_none.csv)
# Usage (from this folder, shimogori env active):  bash run_manualcorrs.sh nomanualcorrs 16
# Inputs must already be prepared (rerun_2d.py prepare ... --root <ROOT>). Nothing is written to PROCESSED.
set -u
V=$1; JOBS=${2:-16}
cd "$(dirname "$0")"
export SHIMO_RERUN_ROOT=$HOME/projects_mnt/ISH_reg_pipeline_rerun2026_noslurm/rerun2026_noslurm_$V/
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

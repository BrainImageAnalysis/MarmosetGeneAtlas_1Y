#! /bin/bash
#SBATCH --mem 16G 
#SBATCH -c 20
#SBATCH -t UNLIMITED
#SBATCH -p ish-adult
#SBATCH -o /home/username/slurm/log/%j-%a.out
#SBATCH -e /home/username/slurm/log/%j-%a.error
#SBATCH --mail-type=ALL

# Backlit sections to blockface sections, state 0 (rigid): runs regme_bl_avg1_antspy2.py for one section.
#
# Submitted as one SLURM job per section by align_bl and align_bl_tsure of
# ISH_2Dreg_slurm_state12_affineinit.ipynb and
# ISH_2Dreg_slurm_state12_affineinit_nobf_slice.ipynb:
#   FNAME=... POSTTRAFO=... FIXED_N=... MOVE_N=... OUT=... bash call_regme_bl_avg1_antspy2.sh
#
# Environment variables:
#   FNAME      file name of the section (img_<n>.nii.gz)
#   POSTTRAFO  prefix of the transform files to write
#   FIXED_N    fixed image: blockface section (NIfTI)
#   MOVE_N     moving image: backlit section (NIfTI)
#   OUT        registered backlit section to write (NIfTI)
#
# The script changes to its own folder before it runs the Python script.

# Inside a SLURM job the commands run with srun; without SLURM they run directly.
if [ -n "$SLURM_JOB_ID" ]; then RUN=srun; else RUN=""; fi

$RUN echo "sh POSTTRAFO:" $POSTTRAFO
$RUN echo "sh FNAME:" $FNAME
$RUN echo "sh FIXED_N:" $FIXED_N
$RUN echo "sh MOVE_N:" $MOVE_N
$RUN echo "sh OUT:" $OUT



# run python script
cd "$(dirname "$(readlink -f "$0")")"
$RUN python regme_bl_avg1_antspy2.py --FNAME $FNAME --POSTTRAFO $POSTTRAFO --FIXED_N $FIXED_N --MOVE_N $MOVE_N --OUT $OUT





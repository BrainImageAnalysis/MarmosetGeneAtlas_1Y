#! /bin/bash
#SBATCH -c 20
#SBATCH -t 240
#SBATCH -p ish-adult
#SBATCH -o /home/username/slurm/log/%j-%a.out
#SBATCH -e /home/username/slurm/log/%j-%a.error
#SBATCH --mail-type=ALL

# Runs apply_avg3D_01_seg_antspy.py for one stack: applies the backlit-to-template transform to a segmentation stack.
# Environment variables: POSTTRAFO, REF_N, MOVE_N, OUT (passed on as the arguments of the same names).
# Run as a SLURM job by align_interpolated_seg_stacks_2_bmcr and align_interpolated_seg_stacks_2_bmcr_tsure in
# ISH_3D_recon_adult-3D.ipynb.

# Inside a SLURM job the commands run with srun; without SLURM they run directly.
if [ -n "$SLURM_JOB_ID" ]; then RUN=srun; else RUN=""; fi

$RUN echo "POSTTRAFO:" $POSTTRAFO
$RUN echo "REF_N:" $REF_N
$RUN echo "MOVE_N:" $MOVE_N
$RUN echo "OUT:" $OUT

# run python script
cd "$(dirname "$(readlink -f "$0")")"
$RUN python apply_avg3D_01_seg_antspy.py --POSTTRAFO $POSTTRAFO --REF_N $REF_N --MOVE_N $MOVE_N --OUT $OUT

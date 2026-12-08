#! /bin/bash
#SBATCH -c 80
#SBATCH -t 240
#SBATCH -p ish-adult
#SBATCH -o /home/username/slurm/log/%j-%a.out
#SBATCH -e /home/username/slurm/log/%j-%a.error
#SBATCH --mail-type=ALL

# Runs regme_avg3D_01_antspy.py: registers the 3D backlit stack of a marmoset to the template.
# Environment variables: MOVE_N, REF_N, OUT, POSTTRAFO (passed on as the arguments of the same names).
# Run as a SLURM job by align_bl_2_bmcabl in ISH_3D_recon_adult-3D.ipynb.

# Inside a SLURM job the commands run with srun; without SLURM they run directly.
if [ -n "$SLURM_JOB_ID" ]; then RUN=srun; else RUN=""; fi

$RUN echo "sh MOVE_N:" $MOVE_N
$RUN echo "sh REF_N:" $REF_N
$RUN echo "sh OUT:" $OUT
$RUN echo "sh POSTTRAFO:" $POSTTRAFO

# run python script
cd "$(dirname "$(readlink -f "$0")")"
$RUN python regme_avg3D_01_antspy.py --MOVE_N $MOVE_N --REF_N $REF_N --OUT $OUT --POSTTRAFO $POSTTRAFO

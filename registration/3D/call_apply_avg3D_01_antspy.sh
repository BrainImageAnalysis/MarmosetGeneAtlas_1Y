#! /bin/bash
#SBATCH -c 20
#SBATCH -t 240
#SBATCH -p ish-adult
#SBATCH -o /home/username/slurm/log/%j-%a.out
#SBATCH -e /home/username/slurm/log/%j-%a.error
#SBATCH --mail-type=ALL

# Runs apply_avg3D_01_antspy.py for one stack: applies a 3D transform to a section stack.
# Environment variables: POSTTRAFO, FIXED_N, MOVE_N, OUT (passed on as the arguments of the same names).
# Run as a SLURM job by align_gene_2_bmcabl and align_gene_2_bmcabl_tsure in ISH_3D_recon_adult-3D.ipynb.

srun echo "sh POSTTRAFO:" $POSTTRAFO
srun echo "sh FIXED_N:" $FIXED_N
srun echo "sh MOVE_N:" $MOVE_N
srun echo "sh OUT:" $OUT

# run python script
cd /home/username/shimogori/shimogori_adult/registration/3D/
srun python apply_avg3D_01_antspy.py --POSTTRAFO $POSTTRAFO --FIXED_N $FIXED_N --MOVE_N $MOVE_N --OUT $OUT

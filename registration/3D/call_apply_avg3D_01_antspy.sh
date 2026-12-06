#! /bin/bash
#SBATCH -c 20
#SBATCH -t 240
#SBATCH -p ish-adult
#SBATCH -o /home/username/slurm/log/%j-%a.out
#SBATCH -e /home/username/slurm/log/%j-%a.error
#SBATCH --mail-type=ALL

srun echo "sh POSTTRAFO:" $POSTTRAFO
srun echo "sh FIXED_N:" $FIXED_N
srun echo "sh MOVE_N:" $MOVE_N
srun echo "sh OUT:" $OUT

# run python script
cd /home/username/shimogori/shimogori_adult/registration/3D/
srun python apply_avg3D_01_antspy.py --POSTTRAFO $POSTTRAFO --FIXED_N $FIXED_N --MOVE_N $MOVE_N --OUT $OUT

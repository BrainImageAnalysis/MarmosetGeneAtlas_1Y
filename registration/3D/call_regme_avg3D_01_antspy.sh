#! /bin/bash
#SBATCH -c 80
#SBATCH -t 240
#SBATCH -p ish-adult
#SBATCH -o /home/username/slurm/log/%j-%a.out
#SBATCH -e /home/username/slurm/log/%j-%a.error
#SBATCH --mail-type=ALL

srun echo "sh MOVE_N:" $MOVE_N
srun echo "sh REF_N:" $REF_N
srun echo "sh OUT:" $OUT
srun echo "sh POSTTRAFO:" $POSTTRAFO

# run python script
cd /home/username/shimogori/shimogori_adult/registration/3D/
srun python regme_avg3D_01_antspy.py --MOVE_N $MOVE_N --REF_N $REF_N --OUT $OUT --POSTTRAFO $POSTTRAFO

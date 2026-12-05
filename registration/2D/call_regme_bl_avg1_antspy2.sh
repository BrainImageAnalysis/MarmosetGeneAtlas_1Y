#! /bin/bash
#SBATCH --mem 16G 
#SBATCH -c 20
#SBATCH -t UNLIMITED
#SBATCH -p ish-adult
#SBATCH -o /home/username/slurm/log/%j-%a.out
#SBATCH -e /home/username/slurm/log/%j-%a.error
#SBATCH --mail-type=ALL

srun echo "sh POSTTRAFO:" $POSTTRAFO
srun echo "sh FNAME:" $FNAME
srun echo "sh FIXED_N:" $FIXED_N
srun echo "sh MOVE_N:" $MOVE_N
srun echo "sh OUT:" $OUT



# run python script
cd /home/username/shimogori/shimogori_adult/registration/2D/
srun python regme_bl_avg1_antspy2.py --FNAME $FNAME --POSTTRAFO $POSTTRAFO --FIXED_N $FIXED_N --MOVE_N $MOVE_N --OUT $OUT





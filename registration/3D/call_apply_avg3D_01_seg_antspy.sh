#! /bin/bash
#SBATCH -c 20
#SBATCH -t 240
#SBATCH -p ish-adult
#SBATCH -o /home/username/slurm/log/%j-%a.out
#SBATCH -e /home/username/slurm/log/%j-%a.error
#SBATCH --mail-type=ALL

srun echo "POSTTRAFO:" $POSTTRAFO
srun echo "REF_N:" $REF_N
srun echo "MOVE_N:" $MOVE_N
srun echo "OUT:" $OUT

# run python script
cd /home/username/shimogori/shimogori_adult/registration/3D/
srun python apply_avg3D_01_seg_antspy.py --POSTTRAFO $POSTTRAFO --REF_N $REF_N --MOVE_N $MOVE_N --OUT $OUT

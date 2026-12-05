#! /bin/bash
#SBATCH -c 20
#SBATCH -t 240
#SBATCH -p ish-adult
#SBATCH -o /home/username/slurm/log/%j-%a.out
#SBATCH -e /home/username/slurm/log/%j-%a.error
#SBATCH --mail-type=ALL

srun echo "sh PRETRAFO:" $PRETRAFO
srun echo "sh POSTTRAFO:" $POSTTRAFO
srun echo "sh BL0_N:" $BL0_N
srun echo "sh BL2_N:" $BL2_N
srun echo "sh FIXED_N:" $FIXED_N
srun echo "sh CMPFIL_N:" $CMPFIL_N
srun echo "sh MOVE_N:" $MOVE_N
srun echo "sh OUT:" $OUT




# run python script
cd /home/username/shimogori/shimogori_adult/registration/2D/
srun python regme_gene03_antspy2_slice.py --PRETRAFO $PRETRAFO --POSTTRAFO $POSTTRAFO --BL0_N $BL0_N --BL2_N $BL2_N --FIXED_N $FIXED_N --CMPFIL_N $CMPFIL_N --MOVE_N $MOVE_N --OUT $OUT 





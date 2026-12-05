#! /bin/bash
#SBATCH --mem 16G 
#SBATCH -c 20
#SBATCH -t UNLIMITED
#SBATCH -p ish-adult
#SBATCH -o /home/username/slurm/log/%j-%a.out
#SBATCH -e /home/username/slurm/log/%j-%a.error
#SBATCH --mail-type=ALL

srun echo "sh POSTTRAFO:" $POSTTRAFO
srun echo "sh OUT:" $OUT
srun echo "sh fixed_n:" $fixed_n
srun echo "sh move_n:" $move_n


# run python script
cd /home/username/shimogori/shimogori_adult/registration/2D/
srun python regme_gene01_affineinit_antspy2.py --POSTTRAFO $POSTTRAFO --OUT $OUT --fixed_n $fixed_n --move_n $move_n





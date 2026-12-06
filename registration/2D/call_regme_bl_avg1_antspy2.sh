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
# Set the folder in the cd line below to the folder of this script.

srun echo "sh POSTTRAFO:" $POSTTRAFO
srun echo "sh FNAME:" $FNAME
srun echo "sh FIXED_N:" $FIXED_N
srun echo "sh MOVE_N:" $MOVE_N
srun echo "sh OUT:" $OUT



# run python script
cd /home/username/shimogori/shimogori_adult/registration/2D/
srun python regme_bl_avg1_antspy2.py --FNAME $FNAME --POSTTRAFO $POSTTRAFO --FIXED_N $FIXED_N --MOVE_N $MOVE_N --OUT $OUT





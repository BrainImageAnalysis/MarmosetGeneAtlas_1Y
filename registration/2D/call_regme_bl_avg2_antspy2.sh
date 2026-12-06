#! /bin/bash
#SBATCH -c 20
#SBATCH -t 240
#SBATCH -p ish-adult
#SBATCH -o /home/username/slurm/log/%j-%a.out
#SBATCH -e /home/username/slurm/log/%j-%a.error
#SBATCH --mail-type=ALL

# Backlit sections to blockface sections, states 1 and 2 (affine): runs regme_bl_avg2_antspy2.py for one section.
#
# Submitted as one SLURM job per section by align_bl and align_bl_tsure of
# ISH_2Dreg_slurm_state12_affineinit.ipynb and
# ISH_2Dreg_slurm_state12_affineinit_nobf_slice.ipynb:
#   PRETRAFO=... POSTTRAFO=... BL0_N=... BL2_N=... FIXED_N=... BLFIL_N=... MOVE_N=... OUT=... bash call_regme_bl_avg2_antspy2.sh
#
# Environment variables:
#   PRETRAFO   transform to start from: Composite.h5 of this section from the state before
#   POSTTRAFO  prefix of the transform files to write
#   BL0_N      registered backlit section before this one, from the state before
#   BL2_N      registered backlit section after this one, from the state before
#   FIXED_N    blockface section (NIfTI)
#   BLFIL_N    registered backlit section smoothed across sections (filterd/ of the state before)
#   MOVE_N     moving image: backlit section (input NIfTI)
#   OUT        registered backlit section to write (NIfTI)
#
# call_regme_bl_avg2_antspy2.sh (states 1 and 2, affine), call_regme_bl_avg2_3_antspy2.sh (states 3 and 4, SyN)
# and call_regme_bl_avg2_4_antspy2.sh (states 5 and higher, SyN) take the same variables and differ in the
# python script they run.
#
# Set the folder in the cd line below to the folder of this script.

srun echo "sh PRETRAFO:" $PRETRAFO
srun echo "sh POSTTRAFO:" $POSTTRAFO
srun echo "sh BL0_N:" $BL0_N
srun echo "sh BL2_N:" $BL2_N
srun echo "sh FIXED_N:" $FIXED_N
srun echo "sh BLFIL_N:" $BLFIL_N
srun echo "sh MOVE_N:" $MOVE_N
srun echo "sh OUT:" $OUT




# run python script
cd /home/username/shimogori/shimogori_adult/registration/2D/
srun python regme_bl_avg2_antspy2.py --PRETRAFO $PRETRAFO --POSTTRAFO $POSTTRAFO --BL0_N $BL0_N --BL2_N $BL2_N --FIXED_N $FIXED_N --BLFIL_N $BLFIL_N --MOVE_N $MOVE_N --OUT $OUT 





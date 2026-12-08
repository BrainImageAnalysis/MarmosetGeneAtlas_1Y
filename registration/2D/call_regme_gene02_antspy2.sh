#! /bin/bash
#SBATCH -c 20
#SBATCH -t 240
#SBATCH -p ish-adult
#SBATCH -o /home/username/slurm/log/%j-%a.out
#SBATCH -e /home/username/slurm/log/%j-%a.error
#SBATCH --mail-type=ALL

# Gene sections to backlit sections, state 1 (affine): runs regme_gene02_antspy2.py for one section.
#
# Submitted as one SLURM job per section by align_ish (ISH_2Dreg_slurm_state12_affineinit.ipynb and
# ISH_2Dreg_slurm_state12_affineinit_nobf_slice.ipynb) and align_ish_tsure
# (ISH_2Dreg_slurm_state12_affineinit_nobf_slice.ipynb):
#   PRETRAFO=... POSTTRAFO=... BL0_N=... BL2_N=... FIXED_N=... CMPFIL_N=... MOVE_N=... OUT=... bash call_regme_gene02_antspy2.sh
#
# Environment variables:
#   PRETRAFO   transform to start from: Composite.h5 of this section from the state before
#   POSTTRAFO  prefix of the transform files to write
#   BL0_N      registered gene section before this one, from the state before
#   BL2_N      registered gene section after this one, from the state before
#   FIXED_N    fixed image: registered backlit section smoothed across sections (out/01_backlit/10/filterd/)
#   CMPFIL_N   registered gene section smoothed across sections (filterd/ of the state before)
#   MOVE_N     moving image: gene section (input NIfTI)
#   OUT        registered gene section to write (NIfTI)
#
# call_regme_gene02_antspy2.sh (state 1, affine), call_regme_gene03_antspy2.sh (state 2, SyN) and
# call_regme_gene03_antspy2_slice.sh (state 2 for chosen sections, SyN with a larger gradient step) take the
# same variables and differ in the python script they run.
#
# The script changes to its own folder before it runs the Python script.

# Inside a SLURM job the commands run with srun; without SLURM they run directly.
if [ -n "$SLURM_JOB_ID" ]; then RUN=srun; else RUN=""; fi

$RUN echo "sh PRETRAFO:" $PRETRAFO
$RUN echo "sh POSTTRAFO:" $POSTTRAFO
$RUN echo "sh BL0_N:" $BL0_N
$RUN echo "sh BL2_N:" $BL2_N
$RUN echo "sh FIXED_N:" $FIXED_N
$RUN echo "sh CMPFIL_N:" $CMPFIL_N
$RUN echo "sh MOVE_N:" $MOVE_N
$RUN echo "sh OUT:" $OUT




# run python script
cd "$(dirname "$(readlink -f "$0")")"
$RUN python regme_gene02_antspy2.py --PRETRAFO $PRETRAFO --POSTTRAFO $POSTTRAFO --BL0_N $BL0_N --BL2_N $BL2_N --FIXED_N $FIXED_N --CMPFIL_N $CMPFIL_N --MOVE_N $MOVE_N --OUT $OUT 





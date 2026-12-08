#! /bin/bash
#SBATCH --mem 16G 
#SBATCH -c 20
#SBATCH -t UNLIMITED
#SBATCH -p ish-adult
#SBATCH -o /home/username/slurm/log/%j-%a.out
#SBATCH -e /home/username/slurm/log/%j-%a.error
#SBATCH --mail-type=ALL

# Gene sections to backlit sections, state 0 (rigid, started from the transform of ants.affine_initializer):
# runs regme_gene01_affineinit_antspy2.py for one section.
#
# Submitted as one SLURM job per section by align_ish (ISH_2Dreg_slurm_state12_affineinit.ipynb and
# ISH_2Dreg_slurm_state12_affineinit_nobf_slice.ipynb) and align_ish_tsure
# (ISH_2Dreg_slurm_state12_affineinit_nobf_slice.ipynb):
#   POSTTRAFO=... OUT=... fixed_n=... move_n=... bash call_regme_gene01_antspy2.sh
#
# Environment variables:
#   POSTTRAFO  prefix of the transform files to write
#   OUT        registered gene section to write (NIfTI)
#   fixed_n    fixed image: registered backlit section smoothed across sections (out/01_backlit/10/filterd/)
#   move_n     moving image: gene section (NIfTI)
#
# The script changes to its own folder before it runs the Python script.

# Inside a SLURM job the commands run with srun; without SLURM they run directly.
if [ -n "$SLURM_JOB_ID" ]; then RUN=srun; else RUN=""; fi

$RUN echo "sh POSTTRAFO:" $POSTTRAFO
$RUN echo "sh OUT:" $OUT
$RUN echo "sh fixed_n:" $fixed_n
$RUN echo "sh move_n:" $move_n


# run python script
cd "$(dirname "$(readlink -f "$0")")"
$RUN python regme_gene01_affineinit_antspy2.py --POSTTRAFO $POSTTRAFO --OUT $OUT --fixed_n $fixed_n --move_n $move_n





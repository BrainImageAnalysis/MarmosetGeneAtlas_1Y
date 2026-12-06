#!/bin/bash 
#SBATCH --mem 16G 
#SBATCH -c 20
#SBATCH -t 240 
#SBATCH -p bigmem
#SBATCH -o /disk/k_raid/usr/skibbe-h/DATA/charissa_ISH/poster/stack_align/log/slurm.out  
#SBATCH -e /disk/k_raid/usr/skibbe-h/DATA/charissa_ISH/poster/stack_align/log/slurm.error  

# Gene section to backlit section, rigid, with the ANTs command-line programs
# (antsRegistration, then antsApplyTransforms).
# Same transform, metric and resolution levels as the transform type ish_affineinit_state0 of
# registration/myregfun4.py, which the notebooks of this folder run through call_regme_gene01_antspy2.sh.
# That type starts from the transform of ants.affine_initializer, this script from [BF,BL1,1].
# The notebooks of this folder do not call this script. registration/regme_gene_01.sh holds the same commands;
# ISH_2Dreg_slurm_isbi.ipynb submits that file as a SLURM job: VAR=value ... bash regme_gene_01.sh
#
# Environment variables:
#   ODIR      output folder; writes ODIR/trafo/trafo_<FNAME>Composite.h5 and ODIR/img/<FNAME>.nii.gz
#   FNAME     name of the section, without extension
#   BF        fixed image
#   BL1       moving image
#   STATE, BL0, BL2, PRETRAFO   printed or stored only, not used by the commands

echo $HOSTNAME 



current=$STATE
output_dir=${ODIR}/img/
trafo_dir=${ODIR}/trafo/

echo "output_dir" $output_dir
echo "trafo_dir" $trafo_dir



POSTTRAFO=${trafo_dir}/trafo_${FNAME}




echo "go"
echo "MOVE: "$BL1
echo "REF1: " $BF
echo "REF0: " $BL0
echo "REF2: " $BL2
echo "POSTTRAFO:" $POSTTRAFO
echo "PRETRAFO:" $PRETRAFO
echo "BF:" $BF

MOVE=$BL1


if true; then
        ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=10 \
                /disk/soft//ANTS/bin/antsRegistration -d 2 -v 1  \
                --float 1 \
                --write-composite-transform 1 \
                --initial-moving-transform [$BF,$MOVE,1] \
                -o [$POSTTRAFO] \
                --transform Rigid[0.1 ] \
                -m Mattes[$BF,$MOVE,1] \
                -c [1000x1000x1000, 1.e-50, 1000] \
                -s 4x4x4 \
                -f 16x8x4
                
fi



if true; then
        OUT=${output_dir}/${FNAME}.nii.gz
        echo "OUT: " $OUT
        /disk/soft//ANTS/bin/antsApplyTransforms -v 1 -d 2 \
        --float 1 \
                -i $MOVE \
                -o $OUT \
                -r $BF \
                -n Linear \
                -t ${POSTTRAFO}Composite.h5 --default-value 1

        
fi

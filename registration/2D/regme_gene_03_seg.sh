#!/bin/bash 
#SBATCH --mem 16G 
#SBATCH -c 20
#SBATCH -t 240 
#SBATCH -p bigmem
#SBATCH -o /path/to/log/slurm.out  
#SBATCH -e /path/to/log/slurm.error  

# ISBI 2023 pipeline: apply the transform of the 2D registration of a gene section to its segmentation. No
# registration is computed.
# The notebooks of this folder do not call this script. align_ish_seg in registration/ISH_2Dreg_slurm_isbi.ipynb
# submits it as one SLURM job per section: VAR=value ... bash 2D/regme_gene_03_seg.sh
#
# Environment variables:
#   BL1       image to transform: the segmentation of the section
#   BF        the backlit section that is nearest to the section, from the smoothed stack of the last state of the
#             backlit registration (defines the grid of the output)
#   PRETRAFO  transform of state 2 of the registration of the gene section
#   ODIR      output folder of this state; FNAME: file name of the section without extension
#   BL0, BL2, FIL, REF_BL and STATE are passed as well; they are not used.
# Writes the transformed segmentation ${ODIR}/img/${FNAME}.nii.gz (linear interpolation, value 1 outside the image).

echo $HOSTNAME 



current=$STATE
output_dir=${ODIR}/img/
trafo_dir=${ODIR}/trafo/

echo "output_dir" $output_dir
echo "trafo_dir" $trafo_dir



POSTTRAFO=${trafo_dir}/trafo_${FNAME}
PRETRAFO_MERGED=${trafo_dir}/trafo_${FNAME}_merged.nii.gz



echo "go"
echo "MOVE: "$BL1
echo "REF1: " $BF
echo "REF0: " $BL0
echo "REF2: " $BL2
echo "REF_BL: " $REF_BL
echo "FIL: " $FIL
echo "POSTTRAFO:" $POSTTRAFO
echo "PRETRAFO:" $PRETRAFO
MOVE=$BL1




if true; then
        OUT=${output_dir}/${FNAME}.nii.gz
        echo "OUT: " $OUT
        /disk/soft//ANTS/bin/antsApplyTransforms -v 1 -d 2 \
        --float 1 \
                -i $MOVE \
                -o $OUT \
                -r $BF \
                -n Linear \
                -t ${PRETRAFO} --default-value 1

        
fi


# Options of antsApplyTransforms used above:
#   -d 2  image dimension        -v 1  verbose output        --float 1  compute with float, not double
#   -i  image to transform          -r  reference image (defines the grid of the output)
#   -o  output image                -n  interpolation
#   -t  transform                   --default-value  value of pixels outside the input image

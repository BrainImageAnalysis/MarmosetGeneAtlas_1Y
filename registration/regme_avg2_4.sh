#!/bin/bash 
#SBATCH --mem 16G 
#SBATCH -c 20
#SBATCH -t 240 
#SBATCH -p bigmem
#SBATCH -o /disk/k_raid/usr/skibbe-h/DATA/charissa_ISH/poster/stack_align/log/slurm.out  
#SBATCH -e /disk/k_raid/usr/skibbe-h/DATA/charissa_ISH/poster/stack_align/log/slurm.error  

# ISBI 2023 pipeline, 2D registration of the backlit sections to the blockface images, states 5 to 10: SyN at
# fine levels (shrink factors 4x2x1).
# Called by align_bl in ISH_2Dreg_slurm_isbi.ipynb, which submits one SLURM job per section and passes the
# environment variables:
#   BL1       moving image: the backlit section before registration
#   BF        blockface image of the section: defines the grid of the output, is not part of the metric
#   BL0, BL2  the two neighbouring sections, as registered in the preceding state
#   FIL       the section in the smoothed stack of the preceding state
#   PRETRAFO  transform of state 2 (affine); it is first converted to a displacement field
#             (${ODIR}/trafo/trafo_${FNAME}_merged.nii.gz), which is the initial transform of the registration
#   ODIR      output folder of this state; FNAME: file name of the section without extension
#   REF_BL and STATE are passed as well; they do not enter the registration.
# The metric is computed against FIL, BL0 and BL2.
# registration/2D/regme_avg2_4.sh holds the same commands.
# Writes ${ODIR}/trafo/trafo_${FNAME}Composite.h5 (and InverseComposite.h5) and the registered section
# ${ODIR}/img/${FNAME}.nii.gz (linear interpolation, value 1 outside the image).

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

  /disk/soft//ANTS/bin/antsApplyTransforms -v 1 -d 2 \
     --float 1 \
         -i $MOVE \
         -o [$PRETRAFO_MERGED,1] \
         -r $BF \
         -n Linear \
         -t ${PRETRAFO}

     ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=10 \
                /disk/soft//ANTS/bin/antsRegistration -d 2 -v 1  \
                --float 1 \
                --write-composite-transform 1 \
                  --initial-moving-transform $PRETRAFO_MERGED \
                -o [$POSTTRAFO] \
                --transform SyN[ 0.05,3,0 ] \
                -m Mattes[$FIL,$MOVE,1] \
                -m Mattes[$BL0,$MOVE,0.5] \
                -m Mattes[$BL2,$MOVE,0.5] \
                 -c [1000x1000x1000, 1.e-50, 500] \
                 -s 4x2x1\
                -f 4x2x1

 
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


# Options of antsRegistration used above:
#   -d 2                            image dimension
#   --float 1                       compute with float, not double
#   --write-composite-transform 1   write the transform as one file, <prefix>Composite.h5
#   --initial-moving-transform      initial transform of the moving image: a transform file, or [target,moving,1]
#                                   to align the two images by their centres of mass
#   -o [prefix]                     prefix of the output transform files
#   --transform                     Rigid[gradientStep], Affine[gradientStep] or
#                                   SyN[gradientStep,updateFieldVarianceInVoxelSpace,totalFieldVarianceInVoxelSpace]
#   -m Mattes[target,moving,weight] metric (Mattes mutual information) with its target image and weight
#   -c [MxNxO,threshold,window]     iterations per level, convergence threshold, convergence window size
#   -s MxNxO                        sigma of the Gaussian smoothing per level
#   -f MxNxO                        shrink factor per level
# Options of antsApplyTransforms used above:
#   -d 2  image dimension        -v 1  verbose output        --float 1  compute with float, not double
#   -i  image to transform          -r  reference image (defines the grid of the output)
#   -o  output image                -n  interpolation
#   -t  transform                   --default-value  value of pixels outside the input image
#   -o [file,1]  write the composite displacement field of the transforms and not a transformed image

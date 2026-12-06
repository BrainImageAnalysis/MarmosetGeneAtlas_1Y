#!/bin/bash 
#SBATCH --mem 16G 
#SBATCH -c 20
#SBATCH -t 240 
#SBATCH -p bigmem
#SBATCH -o /disk/k_raid/usr/skibbe-h/DATA/charissa_ISH/poster/stack_align/log/slurm.out  
#SBATCH -e /disk/k_raid/usr/skibbe-h/DATA/charissa_ISH/poster/stack_align/log/slurm.error  

# Backlit section to blockface section, SyN with the shrink factors 4, 2 and 1, with the ANTs command-line
# programs. antsApplyTransforms first writes PRETRAFO as one displacement field
# (ODIR/trafo/trafo_<FNAME>_merged.nii.gz); antsRegistration starts from it; antsApplyTransforms writes the image.
# Same transform, metrics and resolution levels as the transform type ish_2d_bl_2_4 of registration/myregfun4.py,
# which the notebooks of this folder run through call_regme_bl_avg2_4_antspy2.sh.
# The notebooks of this folder do not call this script. registration/regme_avg2_4.sh holds the same commands;
# ISH_2Dreg_slurm_isbi.ipynb submits that file as a SLURM job: VAR=value ... bash regme_avg2_4.sh
#
# Environment variables:
#   ODIR      output folder; writes ODIR/trafo/trafo_<FNAME>Composite.h5 and ODIR/img/<FNAME>.nii.gz
#   FNAME     name of the section, without extension
#   PRETRAFO  transform to start from
#   BF        fixed image (reference grid of the output only, not part of the metric)
#   BL1       moving image
#   FIL       fixed image: registered section of the state before, smoothed across sections
#   BL0, BL2  fixed images: registered sections before and after this one, from the state before
#   STATE, REF_BL   printed or stored only, not used by the commands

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
#   -d                           image dimension
#   --float 1                    single precision
#   --write-composite-transform  write one transform file (<prefix>Composite.h5)
#   --initial-moving-transform   a transform file, or [fixed,moving,1]: start by matching the centres of mass
#   -o                           prefix of the output transform
#   --transform                  Rigid[gradient step], Affine[gradient step] or
#                                SyN[gradient step, update field variance, total field variance] (voxels)
#   -m                           metric: Mattes[fixed image, moving image, weight]
#   -c                           [iterations per level, convergence threshold, convergence window]
#   -s                           smoothing sigma per level
#   -f                           shrink factor per level (the resolution is divided by it)
# Options of antsApplyTransforms used above:
#   -i  input (moving) image     -o  output image, or [file,1] to write the transform as a displacement field
#   -r  reference image          -n  interpolation
#   -t  transform                --default-value  value outside the moving image

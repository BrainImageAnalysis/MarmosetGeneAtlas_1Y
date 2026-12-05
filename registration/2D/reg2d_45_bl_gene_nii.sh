#!/bin/bash

echo "MID:" $MID
echo "SEG_FLAG:" $SEGFLAG

# run python script
cd /home/username/shimogori/shimogori_adult/registration/2D/
srun python reg2d_4_bl_gene_nii.py --mid $MID
srun python reg2d_5_geneseg_nii.py --mid $MID




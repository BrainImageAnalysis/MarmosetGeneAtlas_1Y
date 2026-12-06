#!/bin/bash 
# SLURM job script that trains the supervised 3D U-Net, five cross-validation folds one after the other.
# It runs segmentation_train.py in segmentation/unet3d/ (see the docstring of that file).
#
# Usage: sbatch push_unet3d_to_slurm.sh
# The script takes no arguments and needs no environment variables to be set.
# Requested below: 1 GPU, 48 CPU cores, 480G of memory, a time limit of 10 days.
# The job log goes to the folder in which sbatch is called, to the files named in the -o and -e lines below.
#SBATCH --gres=gpu:1 
#SBATCH --mem 480G 
#SBATCH -c 48 
#SBATCH -t 10-00:00:00
#SBATCH -o ./20231114_unet3d_wtrafos_%j.out  
#SBATCH -e ./20231114_unet3d_wtrafos_%j.out_err  

echo $HOSTNAME 
# set up the environment modules of the cluster
source /disk/soft/MODULES/init.sh
source /etc/profile.d/modules.sh

# run the training script from the folder of the package
cd /home/username/shimogori/shimogori_adult/segmentation/unet3d/
srun python3 segmentation_train.py


sleep 5
echo "done"

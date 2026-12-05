#!/bin/bash 
#SBATCH --gres=gpu:1 
#SBATCH --mem 480G 
#SBATCH -c 48 
#SBATCH -t 10-00:00:00
#SBATCH -o ./20231114_unet3d_wtrafos_%j.out  
#SBATCH -e ./20231114_unet3d_wtrafos_%j.out_err  

echo $HOSTNAME 
source /disk/soft/MODULES/init.sh
source /etc/profile.d/modules.sh

# run python script
cd /home/username/shimogori/shimogori_adult/segmentation/202311_unet3d/
srun python3 segmentation_train.py


sleep 5
echo "done"

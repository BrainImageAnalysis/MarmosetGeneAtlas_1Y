#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train the supervised 3D U-Net for ISH segmentation, one model per cross-validation fold (five folds).

A training sample is a ministack of 8 consecutive sections: an RGB image of 512 x 512 x 8 voxels and
its binary label. The image stacks are histogram matched and augmented before training (ishloader.py).

Sibling packages with the same files and steps: `unet2d/` trains a 2D U-Net on single sections;
`swinunetr2d_nohistogrammatching/` trains a 2D SwinUNETR on single sections without histogram
matching, colour jitter and blur.

Steps of main():
  0. get_gene_list: read the list of image stack folders and derive the label folders.
  1., 2. train_test_split: split the stacks at random, 80 % for training and 20 % for testing.
  3. check_num_images_labels: keep the stacks with 60 image files and 60 label files.
  4. make_datasets_dataloaders: load and preprocess the training stacks and build one training and one
     validation dataloader per fold (5 folds over the training stacks).
  5. TrainLoop.run_loop: train one model per fold for 300 epochs.
The testing stacks are not used by this script.

Inputs: the file P0_STACK_LIST of train_util_get_files.py (list of image stack folders, read
  by train_util_get_files.py) and the PNG files of the image and label stacks.
Outputs: written by train_loop.py to segmentation/runs/, one
  folder per fold: model weights, loss values, Dice values and figures.

Usage:
  sbatch push_unet3d_to_slurm.sh      runs `python3 segmentation_train.py` on a GPU node
  python3 segmentation_train.py [-f | --troubleshoot_flag]
    --troubleshoot_flag: load only the first 11 sections of each stack, for a short test run.
"""

# Imports
import os
import logging

import torch

import argparse


from monai.config import print_config
from monai.utils import set_determinism


import torchvision


import matplotlib.pyplot as plt
plt.rcParams["figure.figsize"] = plt.rcParamsDefault["figure.figsize"]

# Modules of this package; the folder of the package is added to the import path
import sys
sys.path.append("..")
sys.path.append(".")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # folder of this package
from train_util_get_files import (
    get_gene_list,
    train_test_split,
    check_num_images_labels,
)
from ishloader import make_datasets_dataloaders
from train_loop import TrainLoop


# Print the versions of MONAI, PyTorch and torchvision and the CUDA status to the job log
print('**********************************************************************')
print_config()
print(torch.__version__)
print(torchvision.__version__)
print(torch.cuda.is_available())
print(torch.version.cuda)
print('**********************************************************************')

def main():
    """Run steps 0 to 5 (see the module docstring)."""
    args = create_argparser().parse_args()
    print(f'troubleshoot_flag is {args.troubleshoot_flag}')
    
    # random seed of python, numpy and torch set to 0
    set_determinism(seed=0)
    
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'device: {device}')
    
    # 0 get list of genes for training
    print('in 0 get list of genes for training ------------------------------')
    image_matched_cmps, label_matched_cmps = get_gene_list()
    
    # 1 first call of train_test_split: its result is not kept. The call draws one random permutation, so
    #   the split of step 2 is the second permutation drawn after the seed is set.
    print('in 1 make splits -------------------------------------------------')
    train_test_split(image_matched_cmps, label_matched_cmps)
    
    # 2 split gene lists into training and testing sets
    print('in 2 split gene lists into training and testing sets -------------')
    train_images_, train_labels_, test_images_, test_labels_ = train_test_split(image_matched_cmps, label_matched_cmps)
    
    # 3 keep the stacks that have 60 image files and 60 label files
    print('in 3 sanity check ------------------------------------------------')
    train_images, train_labels, test_images, test_labels = check_num_images_labels(train_images_, train_labels_, test_images_, test_labels_)
    
    # 4 load and preprocess the stacks, get one training and one validation dataloader per fold
    print('in 4 preprocessing -----------------------------------------------')
    train_loaders, val_loaders = make_datasets_dataloaders(train_images, train_labels, args.troubleshoot_flag, nsplits=5)
    
    # 5 train one model per fold
    print('in 5 training loop -----------------------------------------------')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")    
    TrainLoop(train_loaders, val_loaders, device, max_epochs=300).run_loop()
    
def create_argparser():
    """Command line parser with the optional switch --troubleshoot_flag (off when it is not given)."""
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', '--troubleshoot_flag', action=argparse.BooleanOptionalAction)
    return parser


    
if __name__ == "__main__":
    main()

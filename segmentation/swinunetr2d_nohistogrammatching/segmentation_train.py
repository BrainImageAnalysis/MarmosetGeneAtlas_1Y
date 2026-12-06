#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train the supervised 2D SwinUNETR for ISH segmentation, one model per cross-validation fold (five folds).

A training sample is one section: an RGB image of 512 x 512 pixels and its binary label. Histogram
matching, colour jitter and blur are switched off in this package (ishloader.py); the random crop
and the random flips are applied.

Sibling packages with the same files and steps: `unet2d/` trains a 2D U-Net on single sections with
histogram matching, colour jitter and blur; `unet3d/` trains a 3D U-Net on ministacks of 8
consecutive sections with the same preprocessing as `unet2d/`.

Steps of main():
  0. get_gene_list: read the list of image stack folders and derive the label folders.
  1., 2. train_test_split: split the stacks at random, 80 % for training and 20 % for testing.
  3. check_num_images_labels: keep the stacks with 60 image files and 60 label files.
  4. make_datasets_dataloaders: load and preprocess the training stacks and build one training and one
     validation dataloader per fold (5 folds over the training stacks).
  5. TrainLoop.run_loop: train one model per fold for 300 epochs.
The testing stacks are printed to the job log together with the training stacks and are not used by
this script.

Inputs: /home/username/shimogori/shimogori_P0/p0_char_screen_list.txt (list of image stack folders, read
  by train_util_get_files.py) and the PNG files of the image and label stacks.
Outputs: written by train_loop.py to /home/username/shimogori/shimogori_adult/segmentation/runs/, one
  folder per fold: model weights, loss values, Dice values and figures.

Usage:
  sbatch push_swinunetr2d_nohm_to_slurm.sh      runs `python3 segmentation_train.py` on a GPU node
  python3 segmentation_train.py [--troubleshoot_flag]
    --troubleshoot_flag: load only the first 11 sections of each stack, for a short test run.
"""

# Imports
import os
import re
import glob
import random
import numpy as np
import time
import math
import pickle
import shutil
import logging
import tempfile
from datetime import date
from abc import ABC, abstractmethod

import nibabel as nib
import torch

import argparse
from argparse import ArgumentParser, Namespace

import pprint

import monai
from monai.data import ImageDataset, create_test_image_3d, decollate_batch, DataLoader
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric, GeneralizedDiceScore
from monai.transforms import (
    Activations,
    EnsureChannelFirst,
    AsDiscrete,
    Compose,
    RandRotate90,
    RandSpatialCrop,
    ScaleIntensity,
)
from monai.apps import CrossValidation
from monai.config import print_config
from monai.data import CacheDataset, DataLoader, create_test_image_3d
from monai.engines import EnsembleEvaluator, SupervisedEvaluator, SupervisedTrainer
from monai.handlers import MeanDice, StatsHandler, ValidationHandler, from_engine
from monai.inferers import SimpleInferer, SlidingWindowInferer
from monai.losses import DiceLoss
from monai.networks.nets import UNet
from monai.transforms import (
    AddChanneld,
    Activationsd,
    EnsureChannelFirstd,
    AsDiscreted,
    Compose,
    LoadImaged,
    MeanEnsembled,
    RandCropByPosNegLabeld,
    RandRotate90d,
    RandSpatialCropd,
    ScaleIntensityd,
    EnsureTyped,
    VoteEnsembled,
)
from monai.utils import set_determinism


import torch
import torch.nn as nn

import torchvision.transforms as T
from torch.nn import functional as F
import torchmetrics
from torchmetrics.classification.accuracy import Accuracy
import torchmetrics.functional
from torch.utils.tensorboard import SummaryWriter
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, random_split, Subset
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
import torchvision


import skimage
import cv2
from PIL import Image
from numpy.lib import recfunctions as rfn
import ants

from IPython.display import clear_output

import matplotlib.pyplot as plt
plt.rcParams["figure.figsize"] = plt.rcParamsDefault["figure.figsize"]

# Modules of this package; the folder of the package is added to the import path
import sys
sys.path.append('/home/username/shimogori/shimogori_adult/segmentation/swinunetr2d_nohistogrammatching/')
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
    print('\nin 0 get list of genes for training ------------------------------')
    image_matched_cmps, label_matched_cmps = get_gene_list()
        
    # 1 first call of train_test_split: its result is not kept. The call draws one random permutation, so
    #   the split of step 2 is the second permutation drawn after the seed is set.
    print('\nin 1 make splits -------------------------------------------------')
    train_test_split(image_matched_cmps, label_matched_cmps)
    
    # 2 split gene lists into training and testing sets
    print('\nin 2 split gene lists into training and testing sets -------------')
    train_images_, train_labels_, test_images_, test_labels_ = train_test_split(image_matched_cmps, label_matched_cmps)
    
    # 3 keep the stacks that have 60 image files and 60 label files
    print('\nin 3 sanity check ------------------------------------------------')
    train_images, train_labels, test_images, test_labels = check_num_images_labels(train_images_, train_labels_, test_images_, test_labels_)
    print(f'\ntrain_images: {train_images}\n\ntrain_labels: {train_labels}\n\ntest_images:{test_images}\n\ntest_labels:{test_labels}\n\n')
    
    # 4 load and preprocess the stacks, get one training and one validation dataloader per fold
    print('\nin 4 preprocessing -----------------------------------------------')
    train_loaders, val_loaders = make_datasets_dataloaders(train_images, train_labels, args.troubleshoot_flag)
        
    # 5 train one model per fold
    print('\nin 5 training loop -----------------------------------------------')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")    
    TrainLoop(train_loaders, val_loaders, device, max_epochs=300).run_loop()
                   
def create_argparser():
    """Command line parser with the optional switch --troubleshoot_flag (off when it is not given)."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--troubleshoot_flag', action=argparse.BooleanOptionalAction)
    return parser
    
if __name__ == "__main__":
    main()

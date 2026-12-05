#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train swinunetr model with histogram matching on 2D slices for ISH segmentation.
"""

#%%  Import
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
#import torchvision.transforms.functional as tf
import torchvision.transforms as transforms
import torchvision


import skimage
import cv2
from PIL import Image
from numpy.lib import recfunctions as rfn
import ants

from IPython.display import clear_output

import matplotlib.pyplot as plt
#plt.rcParams["figure.figsize"] = (7,12)
plt.rcParams["figure.figsize"] = plt.rcParamsDefault["figure.figsize"]

#%%
import sys
sys.path.append('/home/username/shimogori/shimogori_adult/segmentation/202311_swinunetr2d_nohistogrammatching/')
#sys.path.append("..")
#sys.path.append(".")
from train_util_get_files import (
    get_gene_list,
    train_test_split,
    check_num_images_labels,
)
from ishloader import make_datasets_dataloaders
from train_loop import TrainLoop


#%%
#torch.manual_seed(42)
print('**********************************************************************')
print_config()
print(torch.__version__)
print(torchvision.__version__)
print(torch.cuda.is_available())
print(torch.version.cuda)
print('**********************************************************************')
#%%

def main():
    args = create_argparser().parse_args()
    print(f'troubleshoot_flag is {args.troubleshoot_flag}')
    
    set_determinism(seed=0)
    
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'device: {device}')
        
    # 0 get list of genes for training
    print('\nin 0 get list of genes for training ------------------------------')
    image_matched_cmps, label_matched_cmps = get_gene_list()
        
    # 1 make splits 
    print('\nin 1 make splits -------------------------------------------------')
    train_test_split(image_matched_cmps, label_matched_cmps)
    
    # 2 split gene lists into training and testing sets
    print('\nin 2 split gene lists into training and testing sets -------------')
    train_images_, train_labels_, test_images_, test_labels_ = train_test_split(image_matched_cmps, label_matched_cmps)
    
    # 3 sanity check if the number of images and labels == 60 (training on P0) etc.
    print('\nin 3 sanity check ------------------------------------------------')
    train_images, train_labels, test_images, test_labels = check_num_images_labels(train_images_, train_labels_, test_images_, test_labels_)
    print(f'\ntrain_images: {train_images}\n\ntrain_labels: {train_labels}\n\ntest_images:{test_images}\n\ntest_labels:{test_labels}\n\n')
    
    # 4 apply preprocessing and transforms, get datasets and dataloaders
    print('\nin 4 preprocessing -----------------------------------------------')
    train_loaders, val_loaders = make_datasets_dataloaders(train_images, train_labels, args.troubleshoot_flag)
        
    # 5 run training loop
    print('\nin 5 training loop -----------------------------------------------')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")    
    #TrainLoop(train_loaders, val_loaders, device, max_epochs=300).trainer(1)  # to only run 1 fold
    TrainLoop(train_loaders, val_loaders, device, max_epochs=300).run_loop()
    
    # 6 save meta text, such as images used for train/test, model architecture, etc.
    #print('in 6 save meta text ----------------------------------------------')
    #save_meta_txt(train_images, test_images, models[0], augm_transforms)
                   
def create_argparser():
    parser = argparse.ArgumentParser()
    #parser.add_argument('-f', '--troubleshoot_flag', action=argparse.BooleanOptionalAction)  # action='store_true'
    parser.add_argument('--troubleshoot_flag', action=argparse.BooleanOptionalAction)#action='store_false')
    #add_dict_to_argparser(parser, defaults)
    return parser
    
if __name__ == "__main__":
    main()

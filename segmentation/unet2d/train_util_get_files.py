#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Get the image and label stacks for training and split them into training and testing sets.
P0 images and GePS-generated labels used for training and testing.

A stack is a folder of PNG files, one file per section. The label folder has the path of the image
folder with 'image' replaced by 'label'.

Called by segmentation_train.py (steps 0 to 3).
Input: the file P0_STACK_LIST (set below), one stack per line. The lines that
contain 'done' are used; the folder path is the text before '  --'.
Output: lists of folder paths. No files are written.

The file is the same in `unet2d/` and `unet3d/`; the copy in `swinunetr2d_nohistogrammatching/`
differs in the text of the progress messages only.
"""

import os

# List of the neonatal image stacks (one folder path per line; see the docstring above). Set this to your own
# file, or set the environment variable P0_STACK_LIST.
P0_STACK_LIST = os.environ.get('P0_STACK_LIST', '/home/username/shimogori/shimogori_P0/p0_char_screen_list.txt')
import re
import glob
import random
import numpy as np
import time

import cv2
from PIL import Image
import skimage

import pprint


def get_gene_list():
    """Read the list of stacks and return the image folders and the label folders.

    The image folder of a stack is the text before '  --' in its line, with a '/' at the end. The label
    folder is the same path with 'image' replaced by 'label'.
    Returns (image_matched_cmps, label_matched_cmps): two lists of folder paths in the same order.
    """
    print('in get_gene_list .................................................')
    path_ls = []
    with open(P0_STACK_LIST,'r') as f:
        for line in f:
            if 'done' in line:
                path_ls.append(line)
    path_ls2 = [x.split('  --')[0]+'/' for x in path_ls]
    train_gene_ls = [x.split('/')[-1] for x in path_ls2]
    
    image_matched_cmps = path_ls2
    label_matched_cmps = [x.replace('image','label') for x in image_matched_cmps]
    
    return image_matched_cmps, label_matched_cmps

def train_test_split(image_matched_cmps, label_matched_cmps):
    """Split the stacks at random into 80 % for training and 20 % for testing.

    Uses the global random number generator of numpy (the seed is set in segmentation_train.py).
    Returns (train_images_, train_labels_, test_images_, test_labels_): lists of folder paths.
    """
    print('in train_test_split ..............................................')
    indices = np.random.permutation(len(image_matched_cmps))
    split = int(len(image_matched_cmps)*0.8)
    train_idx, test_idx = indices[:split], indices[split:]

    # image and label folders of the two sets
    train_images_ = [image_matched_cmps[x] for x in train_idx]
    train_labels_ = [label_matched_cmps[x] for x in train_idx]
    
    test_images_ = [image_matched_cmps[x] for x in test_idx]
    test_labels_ = [label_matched_cmps[x] for x in test_idx]
    
    # the image and label lists have the same length and every stack is in one of the two sets
    assert(len(train_images_) == len(train_labels_))
    assert(len(test_images_) == len(test_labels_))
    assert(len(train_images_)+len(test_images_) == len(image_matched_cmps))
    
    print(f'training: {len(train_images_)}, testing: {len(test_images_)}')
    pprint.pprint(test_images_[:2])
    pprint.pprint(test_labels_[:2])
    
    return train_images_, train_labels_, test_images_, test_labels_


def check_num_images_labels(train_images_, train_labels_, test_images_, test_labels_):
    """Keep the stacks that are complete.

    A stack is kept when its image folder and its label folder each hold exactly 60 PNG files and the
    image file at index 5 of the folder listing has three dimensions (height, width, colour channel).
    Returns the filtered lists (train_images, train_labels, test_images, test_labels).
    """
    print('in check_num_images_labels........................................')
    train_images = []
    train_labels = []
    test_images = []
    test_labels = []
    
    for i in range(len(train_images_)):
        if len(glob.glob(train_images_[i]+'*.png')) > 0 and len(glob.glob(train_labels_[i]+'*.png')) > 0:
            if len(glob.glob(train_images_[i]+'*.png')) == len(glob.glob(train_labels_[i]+'*.png')) == 60:
                if len(np.asanyarray(Image.open(glob.glob(train_images_[i]+'*.png')[5])).shape) == 3:
                    train_images.append(train_images_[i])
                    train_labels.append(train_labels_[i])    

    for i in range(len(test_images_)):
        if len(glob.glob(test_images_[i]+'*.png')) > 0 and len(glob.glob(test_labels_[i]+'*.png')) > 0:
            if len(glob.glob(test_images_[i]+'*.png')) == len(glob.glob(test_labels_[i]+'*.png')) == 60:
                if len(np.asanyarray(Image.open(glob.glob(test_images_[i]+'*.png')[5])).shape) == 3:
                    test_images.append(test_images_[i])
                    test_labels.append(test_labels_[i])    
    
    assert(len(train_images) == len(train_labels))
    assert(len(test_images) == len(test_labels))
    print(f'train images: {len(train_images)}, test images: {len(test_images)}')
    
    return train_images, train_labels, test_images, test_labels
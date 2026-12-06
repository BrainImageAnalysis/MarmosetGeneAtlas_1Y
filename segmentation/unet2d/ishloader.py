#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Load ISH image and label stacks, preprocess and augment them,
and build the k-fold training and validation dataloaders.
"""
import glob
import numpy as np
import math

from PIL import Image
import skimage
from skimage.exposure import match_histograms

from sklearn.model_selection import KFold

import torch
from torch.utils.data import DataLoader, Dataset

import torchvision
import torchvision.transforms as transforms
import torchvision.transforms.functional as tf


#%%

# tensor conversion and augmentation transforms
tt = transforms.ToTensor()
augm_transforms = transforms.Compose([
                                        transforms.RandomApply([transforms.ColorJitter(brightness=0.2, contrast=0.3, saturation=0.2, hue=0.1)], p=0.8),
                                        transforms.GaussianBlur(kernel_size=3),
                                    ])
    
    
#%%

# dataset of image and label pairs
class ishDataset_flex(Dataset):
    
    def __init__(self, image_ls: list, label_ls: list):
        self.image_ls = image_ls
        self.label_ls = label_ls
    
    def __getitem__(self, idx):
        image, label = self.image_ls[idx], self.label_ls[idx]

        return image, label
    
                
    def __len__(self):
        return len(self.image_ls)
        
    print("ishDataset_flex ok")
    

    
def load_stack(image_dir, label_dir, troubleshoot_flag):
    label_f = sorted(glob.glob(label_dir+'/*.png'))
    image_f = sorted(glob.glob(image_dir+'/*.png'))
    
    if troubleshoot_flag:
        label_f = label_f[0:11]
        image_f = image_f[0:11]
        print('in troubleshoot mode, only using a subset of the dataset')

    #########################################
    assert(len(image_f)==len(label_f))
    
    if len(image_f) == 0 or len(label_f)==0:
        print(f'labels: {label_dir}, images: {image_dir}')
    
    for idx in range(len(image_f)): 
        # check if they are coming from the same gene
        try:
            assert(image_f[idx].split('/')[-2] == image_f[0].split('/')[-2])
        except:
            print(f'assertion error: {image_f[idx]} and {image_f[0]}')
        try:
            assert(image_f[idx].split('/')[-2] == label_f[0].split('/')[-2])
        except:
            print(f'assertion error: {image_f[idx]} and {label_f[0]}')

        image = np.asarray(Image.open(image_f[idx]))
        label = np.asarray(Image.open(label_f[idx]))

        half = int(image.shape[1]/2)
        image = image[:,half:]
        if len(label.shape) > 2:
            label = label[:,half:,:]
        else:
            label = label[:,half:]

        image = image.astype('float32')
        image = image/255
        
        label = label.astype('float32')
        if label.max() > 1:
            label = label/255


        # label as one binary channel: 0=background, 1=signal
        # if label has a channel channel
        if len(label.shape) > 2:
            newlabel = np.zeros((label[:,:,1].shape))
            newlabel[label[:,:,1] > 0.1] = 1
            label = newlabel
            assert(len(np.unique(label)) <= 3)
        else:  # if label does not have a channel channel
            if len(np.unique(label)) > 2:
                newlabel = np.zeros((label.shape))
                print(label.shape, label.max())
                newlabel[label>0.1] = 1
                label = newlabel
            assert(len(np.unique(label)) <= 2)

        label = tt(label)
        
        if idx == 0:
            image_np = np.zeros((len(image_f), image.shape[0],image.shape[1],image.shape[2]), dtype='float32')
            label_np = torch.zeros((len(image_f), label.shape[0],label.shape[1],label.shape[2]), dtype=torch.float32)
            
    
        image_np[idx,...] = image
        label_np[idx,...] = label


    assert(len(image_np) == len(label_np))

    return image_np, label_np
    

def histogram_matching(image_stack, train_with_transforms_flag, ministack_size=9):  # 9 because the stack size is 2**3=8
    buffer = math.floor(ministack_size/2)

    counter=0

    matched_np = np.copy(image_stack)

    if train_with_transforms_flag:
        for idx in range(image_stack.shape[0]):
            if idx-buffer < 0:
                start = 0
            else:
                start = idx-buffer
    
    
            if start+ministack_size > image_stack.shape[0]:
                counter = counter+1
                this = buffer+counter
                start = image_stack.shape[0] - ministack_size
    
            else:
                this = buffer
    
            ministack = image_stack[start:start+ministack_size,...]
            try:
                assert(ministack.shape[0] == ministack_size)
            except:
                print(f'ministack shape: {ministack.shape}  {ministack_size}')
    
            ministack_median = np.median(ministack, axis=0)
    
            matched = match_histograms(ministack[this,...], ministack_median, channel_axis=-1)
    
            matched_np[idx,...] = matched

    # convert to tensor
    matched_torch = torch.zeros((matched_np.shape[0], matched_np.shape[-1], matched_np.shape[1], matched_np.shape[2]))
    for i in range(matched_np.shape[0]):
        matched_torch[i,:,:,:] = tt(matched_np[i,:,:,:])

    return matched_torch  # (60, 3, 1440, 840)


    
def trafo(image_stack, label_stack, train_with_transforms_flag): 

    if train_with_transforms_flag:
        image_stack = augm_transforms(image_stack)

    i, j, h, w = transforms.RandomResizedCrop.get_params(label_stack,scale=(0.9, 1.5), ratio=(0.9, 1.33))
    output_size = (512,512)
    
    image_stack2 = tf.resized_crop(image_stack, i, j, h, w, output_size, interpolation=transforms.InterpolationMode.NEAREST)
    label_stack2 = tf.resized_crop(label_stack, i, j, h, w, output_size, interpolation=transforms.InterpolationMode.NEAREST)
    
    if np.random.uniform(0,1) > 0.5:
        image_stack2 = tf.hflip(image_stack2)
        label_stack2 = tf.hflip(label_stack2)
    if np.random.uniform(0,1) > 0.5:
        image_stack2 = tf.vflip(image_stack2)
        label_stack2 = tf.vflip(label_stack2)    


    return image_stack2, label_stack2




def make_ministacks(image_stack, label_stack, train_with_transforms_flag):
    zin_size = 1
    
    image_list = []
    label_list = []

    # within the cmps, make subsets of size zin_size
    for i in range(image_stack.shape[0]): # for each im in the cmp, ie each image has its own ministack
        
        image_subset = torch.zeros((zin_size, image_stack.shape[1], image_stack.shape[-2], image_stack.shape[-1]))
        label_subset = torch.zeros((zin_size, label_stack.shape[1], label_stack.shape[-2], label_stack.shape[-1]))

    
        # for the posterior sections, just use the last x (no duplication); i.e. [87,89]
        if i+zin_size > image_stack.shape[0]:
            image_subset = image_stack[-zin_size:,...]
            label_subset = label_stack[-zin_size:,...]
        # for the anterior sections, just use the first x (no duplication), i.e. [0,3]
        elif i-(zin_size//2) < 0:
            image_subset = image_stack[:zin_size,...]
            label_subset = label_stack[:zin_size,...]
        # for all middle sections
        else:
            image_subset = image_stack[i-(zin_size//2):i+(zin_size//2),...]
            label_subset = label_stack[i-(zin_size//2):i+(zin_size//2),...]
            print(image_subset.shape, label_subset.shape)
            print((i+(zin_size//2))-(i-(zin_size//2)), zin_size)
            assert (i+(zin_size//2))-(i-(zin_size//2)) == zin_size
        assert(image_subset.shape[0] == zin_size)
        assert(label_subset.shape[0] == zin_size)


        
        image_subset2, label_subset2 = trafo(image_subset, label_subset, train_with_transforms_flag)


        if True:   # for 2d
            image_subset2 = torch.squeeze(image_subset2, dim=0)  # we want, [C, H, W, Z] format
            label_subset2 = torch.squeeze(label_subset2, dim=0)  # current state is [Z, C, H, W] format        
        
        image_list.append(image_subset2)
        label_list.append(label_subset2)

    
    assert(len(image_list) == len(label_list))

    return image_list, label_list



def make_kfolds(train_images, train_labels):
    nsplits=5
    kf = KFold(n_splits=nsplits)
    kf.get_n_splits(train_images)
    
    train_images_ls = []
    train_labels_ls = []
    val_images_ls = []
    val_labels_ls = []
    for i, (train_index, val_index) in enumerate(kf.split(train_images)):
        print(f'Fold {i}:')
        print(f'  Train: index={train_index}')
        print(f'  Val  :  index={val_index}')
        train_images_ls.append([train_images[x] for x in train_index])
        train_labels_ls.append([train_labels[x] for x in train_index])
        
        val_images_ls.append([train_images[x] for x in val_index])
        val_labels_ls.append([train_labels[x] for x in val_index])
        
    assert(len(train_images_ls) == len(train_labels_ls))
    assert(len(val_images_ls) == len(val_labels_ls))
    
    print(f'train_images_ls: {len(train_images_ls)}, val_images_ls: {len(val_images_ls)}')
    
    return train_images_ls, train_labels_ls, val_images_ls, val_labels_ls
    

def apply_preprocessing(train_images_ls, train_labels_ls, val_images_ls, val_labels_ls, troubleshoot_flag):
    # training images and labels
    train_images_list_all = []
    train_labels_list_all = []
    
    train_with_transforms_flag=True
    
    for i in range(len(train_images_ls)):  # list of list of cmps
        train_images_1fold=[]
        train_labels_1fold=[]
        
        for j in range(len(train_images_ls[i])):  # list of cmps in 1 list
            image_np, label_np = load_stack(train_images_ls[i][j], train_labels_ls[i][j], troubleshoot_flag) #image: (60, 1440, 840, 3), label: torch.Size([60, 1, 1440, 840])
    
            if train_with_transforms_flag:
                new_image_np = histogram_matching(image_np, train_with_transforms_flag=True)  # torch.Size([60, 3, 1440, 840])
            else:
                new_image_np = histogram_matching(image_np, train_with_transforms_flag=False)
                
            assert(len(new_image_np) == len(label_np))
    
            if train_with_transforms_flag:
                ministack_images, ministack_labels = make_ministacks(new_image_np, label_np, train_with_transforms_flag=True)
            else:
                ministack_images, ministack_labels = make_ministacks(new_image_np, label_np, train_with_transforms_flag=False)
                
            assert(len(ministack_images) == len(ministack_labels))
            train_images_1fold.extend(ministack_images)
            train_labels_1fold.extend(ministack_labels)
            assert(len(train_images_1fold) == len(train_labels_1fold))
            print(f'done {train_images_ls[i][j]}   train_images_1fold: {len(train_images_1fold)}, train_labels_1fold: {len(train_labels_1fold)}')
        
        train_images_list_all.append(train_images_1fold)
        train_labels_list_all.append(train_labels_1fold)
        assert(len(train_images_list_all) == len(train_images_list_all))
    
    print(f'images: {len(train_images_list_all)}, labels: {len(train_labels_list_all)}')
    
    # validation images and labels
    val_images_list_all = []
    val_labels_list_all = []
    
    for i in range(len(val_images_ls)):  # list of list of cmps
        val_images_1fold=[]
        val_labels_1fold=[]
        for j in range(len(val_images_ls[i])):  # list of cmps
            image_np, label_np = load_stack(val_images_ls[i][j], val_labels_ls[i][j], troubleshoot_flag) #image: (60, 1440, 840, 3), label: torch.Size([60, 3, 1440, 840])
    
            if train_with_transforms_flag:
                new_image_np = histogram_matching(image_np, train_with_transforms_flag=True)  # torch.Size([60, 3, 1440, 840])
            else:
                new_image_np = histogram_matching(image_np, train_with_transforms_flag=False)
                
            assert(len(new_image_np) == len(label_np))
    
            if train_with_transforms_flag:
                ministack_images, ministack_labels = make_ministacks(new_image_np, label_np, train_with_transforms_flag=True)
            else:
                ministack_images, ministack_labels = make_ministacks(new_image_np, label_np, train_with_transforms_flag=False)
                
            assert(len(ministack_images) == len(ministack_labels))
    
            val_images_1fold.extend(ministack_images)
            val_labels_1fold.extend(ministack_labels)
            assert(len(val_images_1fold) == len(val_labels_1fold))
        
        val_images_list_all.append(val_images_1fold)
        val_labels_list_all.append(val_labels_1fold)
        assert(len(val_images_list_all) == len(val_images_list_all))
    
    print(f'images: {len(val_images_list_all)}, labels: {len(val_labels_list_all)}')
    
    
    return train_images_list_all, train_labels_list_all, val_images_list_all, val_labels_list_all

    
    
def make_datasets_dataloaders(train_images, train_labels, troubleshoot_flag, nsplits=5):
    
    train_images_ls, train_labels_ls, val_images_ls, val_labels_ls = make_kfolds(train_images, train_labels)
    train_images_list_all, train_labels_list_all, val_images_list_all, val_labels_list_all = apply_preprocessing(train_images_ls, train_labels_ls, val_images_ls, val_labels_ls, troubleshoot_flag)
    
    folds = list(range(nsplits))
    
    train_dataset = [ishDataset_flex(train_images_list_all[k], train_labels_list_all[k]) for k in folds]
    train_loaders = [DataLoader(train_dataset[k], batch_size=4, shuffle=True, num_workers=4, drop_last=True) for k in folds]
    
    val_dataset = [ishDataset_flex(val_images_list_all[k], val_labels_list_all[k]) for k in folds]
    val_loaders = [DataLoader(val_dataset[k], batch_size=1, shuffle=True, num_workers=4, drop_last=True) for k in folds]
    
    return train_loaders, val_loaders
    
    
    

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Load ISH image and label stacks, preprocess and augment them, and build the k-fold training and
validation dataloaders of the 3D U-Net.

Called by segmentation_train.py:
  make_datasets_dataloaders(train_images, train_labels, troubleshoot_flag, nsplits=5)

Input: the image folders and label folders of the training stacks (one folder per stack, one PNG file
per section; 60 sections per stack, the first 11 in troubleshoot mode).
Output: five training and five validation dataloaders, one pair per fold. No files are written.

The training stacks are split into 5 folds (make_kfolds). Every stack of every fold, training and
validation, then goes through these steps (apply_preprocessing):
  1. load_stack: read the PNG files, keep the right half of each section image, scale the image to
     0-1 and make the label binary (0 = background, 1 = signal).
  2. histogram_matching: match the histogram of each section to the median image of a window of 9
     neighbouring sections.
  3. make_ministacks and trafo: one sample per section, a ministack of 8 consecutive sections. The
     image gets colour jitter and Gaussian blur; image and label get the same random crop, resized to
     512 x 512, and the same random flips. The whole ministack gets the same crop and flips.
A stack is loaded and processed once for every fold. The random augmentation is drawn once per sample
when the datasets are built; the samples are kept in memory and reused in every epoch.

Samples of this package: image [3, 512, 512, 8] (RGB, height, width, sections; values 0 to 1), label
[1, 512, 512, 8] (values 0 and 1). Training batches hold 4 samples, validation batches 1 sample.

Sibling packages: `unet2d/ishloader.py` makes one sample per single section (samples [3, 512, 512]
and [1, 512, 512]); `swinunetr2d_nohistogrammatching/ishloader.py` does the same and switches off
histogram matching, colour jitter and blur.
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



# tt converts an array to a tensor. augm_transforms is the colour augmentation of the images:
# colour jitter with probability 0.8, then Gaussian blur with a 3 x 3 kernel.
tt = transforms.ToTensor()
augm_transforms = transforms.Compose([
                                        transforms.RandomApply([transforms.ColorJitter(brightness=0.2, contrast=0.3, saturation=0.2, hue=0.1)], p=0.8),
                                        transforms.GaussianBlur(kernel_size=3),
                                    ])
    
    

class ishDataset_flex(Dataset):
    """Dataset of image and label tensors that are held in memory; item idx is the pair (image, label)."""
    
    def __init__(self, image_ls: list, label_ls: list):
        self.image_ls = image_ls
        self.label_ls = label_ls
    
    def __getitem__(self, idx):
        image, label = self.image_ls[idx], self.label_ls[idx]

        return image, label
    
                
    def __len__(self):
        return len(self.image_ls)
        
    # printed once, when the class is defined at import
    print("ishDataset_flex ok")
    

    
def load_stack(image_dir, label_dir, troubleshoot_flag=True):
    """Read one image stack and its label stack from PNG files.

    The files of the two folders are sorted by name and paired by position. Only the right half of each
    section image (columns from half the width) is kept. In troubleshoot mode only the first 11 files
    are read.
    Image: divided by 255, float32, values 0 to 1.
    Label: divided by 255 when its maximum is above 1, then made binary (0 = background, 1 = signal). A
    label with a channel axis is 1 where its second channel is above 0.1. A label without a channel axis
    that has more than two values is 1 where it is above 0.1.

    Returns image_np, a numpy array [sections, H, W, 3], and label_np, a torch tensor [sections, 1, H, W].
    """
    label_f = sorted(glob.glob(label_dir+'/*.png'))
    image_f = sorted(glob.glob(image_dir+'/*.png'))
    
    if troubleshoot_flag:
        label_f = label_f[0:11]
        image_f = image_f[0:11]
        print('in troubleshoot mode, only using a subset of the dataset')

    assert(len(image_f)==len(label_f))
    
    if len(image_f) == 0 or len(label_f)==0:
        print(f'labels: {label_dir}, images: {image_dir}')
    
    for idx in range(len(image_f)): 
        # the image and label files must lie in folders of the same name (same gene);
        # a difference is printed and does not stop the run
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

        # keep the right half of the section image
        half = int(image.shape[1]/2)
        image = image[:,half:]
        if len(label.shape) > 2:
            label = label[:,half:,:]
        else:
            label = label[:,half:]

        # image values 0 to 1
        image = image.astype('float32')
        image = image/255
        
        label = label.astype('float32')
        if label.max() > 1:
            label = label/255


        # label as one binary channel: 0=background, 1=signal
        # label with a channel axis: signal where the second channel is above 0.1
        if len(label.shape) > 2:
            newlabel = np.zeros((label[:,:,1].shape))
            newlabel[label[:,:,1] > 0.1] = 1
            label = newlabel
            assert(len(np.unique(label)) <= 3)
        else:  # label without a channel axis; with more than two values: signal where the value is above 0.1
            if len(np.unique(label)) > 2:
                newlabel = np.zeros((label.shape))
                print(label.shape, label.max())
                newlabel[label>0.1] = 1
                label = newlabel
            assert(len(np.unique(label)) <= 2)

        # [H, W] -> tensor [1, H, W]
        label = tt(label)
        
        # allocate the two stacks with the size of the first section
        if idx == 0:
            image_np = np.zeros((len(image_f), image.shape[0],image.shape[1],image.shape[2]), dtype='float32')
            label_np = torch.zeros((len(image_f), label.shape[0],label.shape[1],label.shape[2]), dtype=torch.float32)
            
    
        image_np[idx,...] = image
        label_np[idx,...] = label


    assert(len(image_np) == len(label_np))

    return image_np, label_np
    

def histogram_matching(image_stack, train_with_transforms_flag, ministack_size=9):  # 9 because the stack size is 2**3=8
    """Match the histogram of each section to the median image of its neighbouring sections.

    image_stack: numpy array [sections, H, W, 3], values 0 to 1.
    With train_with_transforms_flag True: the window of section idx is `ministack_size` consecutive
    sections, centred on idx and moved inside the stack at its two ends. The section is matched
    (skimage match_histograms, each colour channel separately) to the pixel-wise median of its window.
    For the first `ministack_size // 2` sections the window starts at section 0 and the section that is
    matched and stored is the one at position `ministack_size // 2` of the window.
    With train_with_transforms_flag False the images are not changed.

    Returns a torch tensor [sections, 3, H, W].
    """
    # number of sections on each side of the centre of the window
    buffer = math.floor(ministack_size/2)

    counter=0

    matched_np = np.copy(image_stack)

    if train_with_transforms_flag:
        for idx in range(image_stack.shape[0]):
            # first section of the window
            if idx-buffer < 0:
                start = 0
            else:
                start = idx-buffer
    
    
            # end of the stack: the window stays on the last ministack_size sections and the position
            # of the section inside the window (`this`) moves on by one for each section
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
    
            # pixel-wise median image of the window
            ministack_median = np.median(ministack, axis=0)
    
            matched = match_histograms(ministack[this,...], ministack_median, channel_axis=-1)
    
            matched_np[idx,...] = matched

    # numpy [sections, H, W, 3] -> tensor [sections, 3, H, W]
    matched_torch = torch.zeros((matched_np.shape[0], matched_np.shape[-1], matched_np.shape[1], matched_np.shape[2]))
    for i in range(matched_np.shape[0]):
        matched_torch[i,:,:,:] = tt(matched_np[i,:,:,:])

    return matched_torch  # e.g. (60, 3, 1440, 840)


    
def trafo(image_stack, label_stack, train_with_transforms_flag): 
    """Augment one ministack and crop it to 512 x 512.

    image_stack: tensor [Z, 3, H, W]; label_stack: tensor [Z, 1, H, W]; Z is the number of sections.
    With train_with_transforms_flag True the image gets colour jitter and Gaussian blur (augm_transforms).
    Image and label always get the same random crop (box of RandomResizedCrop.get_params with scale 0.9
    to 1.5 and ratio 0.9 to 1.33), resized to 512 x 512 with nearest-neighbour interpolation, and the
    same horizontal flip and vertical flip, each with probability 0.5.

    Returns the image [Z, 3, 512, 512] and the label [Z, 1, 512, 512].
    """

    if train_with_transforms_flag:
        image_stack = augm_transforms(image_stack)

    # crop box, the same for the image and the label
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
    """Make one sample per section of a stack.

    image_stack: tensor [sections, 3, H, W]; label_stack: tensor [sections, 1, H, W].
    A sample is a ministack of `zin_size` consecutive sections that is passed through `trafo`. Here
    zin_size is 8: the ministack of section i holds the sections i-4 to i+3. For the first 4 sections it
    is the first 8 sections of the stack, and for the last 7 sections it is the last 8 sections. The
    section axis is moved to the end.

    Returns two lists with one entry per section: images [3, 512, 512, 8] and labels [1, 512, 512, 8].
    """
    zin_size = 8
    
    image_list = []
    label_list = []

    # one ministack of zin_size sections for each section of the stack
    for i in range(image_stack.shape[0]): # each section has its own ministack
        
        image_subset = torch.zeros((zin_size, image_stack.shape[1], image_stack.shape[-2], image_stack.shape[-1]))
        label_subset = torch.zeros((zin_size, label_stack.shape[1], label_stack.shape[-2], label_stack.shape[-1]))

    
        # end of the stack (posterior sections): the last zin_size sections
        if i+zin_size > image_stack.shape[0]:
            image_subset = image_stack[-zin_size:,...]
            label_subset = label_stack[-zin_size:,...]
        # start of the stack (anterior sections): the first zin_size sections
        elif i-(zin_size//2) < 0:
            image_subset = image_stack[:zin_size,...]
            label_subset = label_stack[:zin_size,...]
        # middle of the stack: the sections i - zin_size//2 to i + zin_size//2 - 1
        else:
            image_subset = image_stack[i-(zin_size//2):i+(zin_size//2),...]
            label_subset = label_stack[i-(zin_size//2):i+(zin_size//2),...]
            assert (i+(zin_size//2))-(i-(zin_size//2)) == zin_size
        assert(image_subset.shape[0] == zin_size)
        assert(label_subset.shape[0] == zin_size)

        
        image_subset2, label_subset2 = trafo(image_subset, label_subset, train_with_transforms_flag)


        if True:
            image_subset2 = torch.permute(image_subset2, (1,2,3,0))  # [Z, C, H, W] -> [C, H, W, Z]
            label_subset2 = torch.permute(label_subset2, (1,2,3,0))  # [Z, 1, H, W] -> [1, H, W, Z]
        
        image_list.append(image_subset2)
        label_list.append(label_subset2)

    
    assert(len(image_list) == len(label_list))

    return image_list, label_list



def make_kfolds(train_images, train_labels):
    """Split the training stacks into 5 folds (sklearn KFold without shuffling).

    Returns four lists with one entry per fold: the image folders and the label folders of the stacks
    used for training, and the image folders and the label folders of the stacks used for validation.
    """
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
    """Load and preprocess the stacks of every fold.

    Each training stack and each validation stack of a fold goes through load_stack, histogram_matching
    and make_ministacks. `train_with_transforms_flag` is set to True here: histogram matching, colour
    jitter and blur are applied to the training stacks and to the validation stacks.

    Returns four lists with one entry per fold. Each entry is the list of the sample tensors of that
    fold: training images, training labels, validation images, validation labels.
    """
    # training images and labels of every fold
    train_images_list_all = []
    train_labels_list_all = []
    
    train_with_transforms_flag=True
    
    for i in range(len(train_images_ls)):  # folds
        train_images_1fold=[]
        train_labels_1fold=[]
        
        for j in range(len(train_images_ls[i])):  # stacks of one fold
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
    
    # validation images and labels of every fold
    val_images_list_all = []
    val_labels_list_all = []
    
    for i in range(len(val_images_ls)):  # folds
        val_images_1fold=[]
        val_labels_1fold=[]
        for j in range(len(val_images_ls[i])):  # stacks of one fold
            image_np, label_np = load_stack(val_images_ls[i][j], val_labels_ls[i][j], troubleshoot_flag) #image: (60, 1440, 840, 3), label: torch.Size([60, 1, 1440, 840])
    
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
    """Build the training and validation dataloaders of every fold.

    train_images, train_labels: lists of the image folders and label folders of the training stacks.
    Returns (train_loaders, val_loaders), two lists with one DataLoader per fold. Training loaders:
    batch size 4, shuffled, the last incomplete batch is dropped. Validation loaders: batch size 1,
    shuffled.
    """
    
    train_images_ls, train_labels_ls, val_images_ls, val_labels_ls = make_kfolds(train_images, train_labels)
    train_images_list_all, train_labels_list_all, val_images_list_all, val_labels_list_all = apply_preprocessing(train_images_ls, train_labels_ls, val_images_ls, val_labels_ls, troubleshoot_flag)
    
    folds = list(range(nsplits))
    
    train_dataset = [ishDataset_flex(train_images_list_all[k], train_labels_list_all[k]) for k in folds]
    train_loaders = [DataLoader(train_dataset[k], batch_size=4, shuffle=True, num_workers=4, drop_last=True) for k in folds]
    
    val_dataset = [ishDataset_flex(val_images_list_all[k], val_labels_list_all[k]) for k in folds]
    val_loaders = [DataLoader(val_dataset[k], batch_size=1, shuffle=True, num_workers=4, drop_last=True) for k in folds]
    
    return train_loaders, val_loaders
    
    
    

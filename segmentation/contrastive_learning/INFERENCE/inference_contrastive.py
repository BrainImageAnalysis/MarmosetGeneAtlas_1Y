#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inference with the contrastive models (all six settings).

Applies the trained models of the six settings of the contrastive model (with / without pretraining; loss not
reweighted, reweighted, reweighted2) to the gene section images and saves one map per section and model. It belongs
to the inference part of the segmentation step; segmentation/meta_net/average_segs.ipynb averages the maps of all
models afterwards.

Reads
  - model files *_best_statedict.pt in the six folders of `models_root`
    (segmentation/contrastive_learning/OUTPUTS/models/<setting>/, see SETTINGS), written by the training notebooks
    in contrastive_learning/CODE/; they are loaded to the CPU first
  - RGB section images imgRGB*.nii.gz in <pipeline_root>/data/<marmoset>/out/<compartment>/3/rgb/
    for every gene compartment (*_gene) of every marmoset folder (named like R08_0451) that has them
Writes
  - <odir>/<family>/<model>/<marmoset>_<compartment>_state2/img*.nii.gz: the output of one model for one section
    (2D, float, affine of the input section). <family> is the name given in SETTINGS, <model> the model file name up
    to '_maxepochs'; the output file has the input name without 'RGB'. '_state2' is a constant part of the folder
    name. odir = <pipeline_root>/segs2024/
How to run
  python inference_contrastive.py      (no arguments; edit `pipeline_root` in the file). The '#%%' lines divide the
  file into cells for editors that run a script cell by cell.

Each model is applied to the whole section in one pass (no sliding window). The decoder ends with a sigmoid. For the
setting 20240617_nopretrain_reweighted2 a second sigmoid is applied to the output, as in the maps of this setting
that went into the published average (SETTINGS, third value).
"""
import logging
import os
import sys

import nibabel as nib
import numpy as np
import torch

from monai.inferers import SlidingWindowInferer

from numpy.lib import recfunctions as rfn

#%% folders
# Set this to your own path (it ends with '/').
# pipeline_root: folder of the registration pipeline. Used here: data/ (one folder per marmoset), segs2024/ (model outputs)
pipeline_root = '/path/to/ISH_reg_pipeline/'

#%%
import torch
import torch.nn as nn

import os
import re
import glob
import random
import numpy as np
import time
import cv2
import pickle
import shutil


from PIL import Image

from monai.inferers import sliding_window_inference

import torchvision.transforms as transforms

from IPython.display import clear_output

import matplotlib.pyplot as plt
plt.rcParams["figure.figsize"] = (10,6)

from numpy.lib import recfunctions as rfn
#%% versions and device
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.version.cuda)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device
#%% input folders
# marmosets: the folders of the data folder that are named like a marmoset ID (e.g. R08_0451) and hold RGB section
# images (out/<compartment>/3/rgb/)
# (stored: the IDs listed in data/0mids_w_bls.txt, the marmosets of the last session)
data_root = pipeline_root+'data/'
mid_ls = sorted(os.path.basename(p.rstrip('/')) for p in glob.glob(data_root+'R[0-9][0-9]_[0-9][0-9][0-9][0-9]/') if glob.glob(p+'out/*_gene/3/rgb/'))
print(len(mid_ls), mid_ls)

# inf_idir_ls: one folder of section images per gene compartment of the listed marmosets
inf_idir_ls = []    
for mid in mid_ls:
    test_im_root = pipeline_root+'data/'+mid+'/out/'
    dir_ls = sorted([os.path.join(test_im_root, x) + '/3/rgb/' for x in os.listdir(test_im_root) if '_gene' in x])
    inf_idir_ls.extend(dir_ls)
print(inf_idir_ls[:5])
#%% model definition

# encoder and decoder of a U-Net with two pooling levels (no skip connections)

def convbnrelu2(in_channels, out_channels):
    """3x3 convolution (same padding), batch normalisation and LeakyReLU."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding='same', bias=True),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(), 
    )

def convbnrelu2_T(in_channels, out_channels):
    """2x2 transposed convolution with stride 2 (doubles height and width), batch normalisation and LeakyReLU."""
    return nn.Sequential(
        nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, bias=True),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(), 
    )

class unet_encoder(nn.Module):
    """Encoder: convolution block, 2x2 max pooling, convolution block, 2x2 max pooling, bottleneck block.

    Input [B, in_channels, H, W]; output [B, init_features*4, H//4, W//4]. `out_channels` is stored but not used.
    """
    def __init__(self, in_channels=3, out_channels=1, init_features=16):
        super(unet_encoder, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.init_features = init_features
        
        self.conv_down1 = convbnrelu2(in_channels, init_features)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv_down2 = convbnrelu2(init_features, init_features*2)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.bottleneck = convbnrelu2(init_features*2, init_features*4)  # 3x3 convolution block with init_features*4 output channels
    
    def forward(self, x):
        enc1 = self.conv_down1(x)
        
        enc2 = self.conv_down2(self.maxpool1(enc1))
        bottleneck = self.bottleneck(self.maxpool2(enc2))
        
        return bottleneck

class unet_decoder(nn.Module):
    """Decoder: two steps of transposed convolution and convolution block, then a 1x1 convolution and a sigmoid.

    Input [B, init_features*4, h, w]; output [B, out_channels, 4*h, 4*w] with values between 0 and 1.
    """
    def __init__(self, init_features=16, out_channels=1):
        super(unet_decoder, self).__init__()
    
        self.convT2 = convbnrelu2_T(init_features*4, init_features*2)
        self.conv_up2 = convbnrelu2(init_features*2, init_features*2)
        
        
        self.convT1 = convbnrelu2_T(init_features*2, init_features)
        self.conv_up1 = convbnrelu2(init_features, init_features)   
        
        self.final_layer = nn.Conv2d(init_features, out_channels, kernel_size=1)

    def forward(self, bottleneck):
        
        dec2 = self.convT2(bottleneck)
        dec2 = self.conv_up2(dec2)
        
        dec1 = self.convT1(dec2)
        dec1 = self.conv_up1(dec1)
        
        out = self.final_layer(dec1)
        out = torch.sigmoid(out)
        
        return(out)

#%% the model: encoder followed by decoder
from IPython.display import clear_output

class SegModel(nn.Module):
    """Segmentation model: `unet_encoder` followed by `unet_decoder`.

    forward(x) returns (bottleneck, preds): the encoder output and the decoder output for an RGB input [B, 3, H, W].
    """

    def __init__(self):
        super(SegModel, self).__init__()

        self.hidden_dim = 32
        self.bottleneck_ch = 64
        self.bottleneck_w = 24
        self.bottleneck_h = 24
    
        self.encoder = unet_encoder(in_channels=3, out_channels=1, init_features=16)
        self.decoder = unet_decoder(init_features=16, out_channels=1)

    
    def forward(self, x):        
        bottleneck = self.encoder(x)
        preds = self.decoder(bottleneck)
        return (bottleneck, preds)
#%% the six settings
# folder with the model files of all settings: segmentation/contrastive_learning/OUTPUTS/models/
models_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'OUTPUTS', 'models') + '/'

# folder of the model files of one setting -> (name of its output folder in segs2024/, number of sigmoids).
# The decoder ends with a sigmoid (1). The maps of 20240617_nopretrain_reweighted2 were saved after a second sigmoid (2).
SETTINGS = {
    '202406_nopretrain':               ('contrastive_nopretrain', 1),
    '20240617_nopretrain_reweighted1': ('contrastive_nopretrain_reweighted', 1),
    '20240617_nopretrain_reweighted2': ('contrastive_nopretrain_reweighted2', 2),
    '202406_wpretrain':                ('contrastive_wpretrain', 1),
    '20240617_wpretrain_reweighted1':  ('contrastive_wpretrain_reweighted', 1),
    '20240617_wpretrain_reweighted2':  ('contrastive_wpretrain_reweighted2', 1),
}

def load_models(run_dir):
    """Load every file *_best_statedict.pt of one setting folder to the CPU.

    Returns pth_dict: model file name -> loaded file (a dict; the weights are under 'model_state_dict').
    """
    models_f = sorted(glob.glob(run_dir+'*_best_statedict.pt'))
    assert len(models_f) > 0, f'no model files *_best_statedict.pt in {run_dir}'
    pth_dict = dict()
    for f in range(len(models_f)):  # for each model
        pth = torch.load(models_f[f], map_location=torch.device('cpu'))
        identifier = models_f[f].split('/')[-1]
        print(f'key: {identifier}')
        pth_dict[identifier] = pth
        del pth
    return pth_dict

#%% run inference
ttt = transforms.ToTensor()   # [H, W, 3] array -> [3, H, W] tensor; 8-bit values are scaled to 0-1

# root folder of the outputs
odir = pipeline_root+'segs2024/'

for setting in SETTINGS:   # one setting (five models) at a time
    family, n_sigmoid = SETTINGS[setting]
    pth_dict = load_models(models_root+setting+'/')

    for i in range(len(inf_idir_ls)):   # one gene compartment at a time (stored: range(189,len(inf_idir_ls)), the folders left in the last session)
        f = sorted(glob.glob(inf_idir_ls[i]+'*imgRGB*.nii.gz'))
    
        for z in range(len(f)):   # one section at a time
            # RGB NIfTI (structured dtype) -> [H, W, 3] array -> tensor [1, 3, H, W] on the device
            og_nibo = nib.load(f[z])
            im = np.asanyarray(og_nibo.dataobj)
            im = rfn.structured_to_unstructured(im)
            im = ttt(im)
            im = torch.unsqueeze(im,0)
            im = im.to(device)
        
        
            # every model is built and filled with its weights for every section
            for model_id in pth_dict:
                clear_output(wait=True)
                print(model_id)
                pth = pth_dict[model_id]
                model = SegModel().to(device)
                model.load_state_dict(pth['model_state_dict'])
        
        
                # output folder <odir>/<family>/<model>/: the family name of the setting (SETTINGS) and the model file
                # name up to '_maxepochs'
                sub2_name = model_id.split('_maxepochs')[0]
            
                opath_root = odir+family+'/'+sub2_name+'/'
                os.makedirs(opath_root, exist_ok=True)
            
            
                # the model is applied to the whole section in one pass and returns (bottleneck, prediction).
                # Height and width of the prediction are those of the section rounded down to a multiple of 4
                # (two 2x2 poolings, then two up-samplings by 2).
                _,pred = model(im)
                # the decoder already ends with a sigmoid. For the setting with n_sigmoid = 2 a second sigmoid is applied;
                # after it the values lie between 0.5 and 0.73
                for _ in range(n_sigmoid-1):
                    pred = torch.sigmoid(pred)
        
        
                if z == 50 and plt.isinteractive():   # show the input and the output for section 50 of each compartment (in an interactive session only)
                
                    plt.subplot(121)
                    plt.imshow(torch.permute(im.detach().cpu()[0], (1,2,0)))
                    plt.subplot(122)
                    plt.imshow(pred[0,0].detach().cpu())
                    plt.title(model_id)
                    plt.tight_layout()
                    plt.show()
            
                newnibo = nib.Nifti1Image(pred[0,0].detach().cpu().numpy(), og_nibo.affine)
            
                # compartment and marmoset from the input path; the file keeps the input name without 'RGB'
                cmp = [x for x in f[z].split('/') if '_gene' in x][0]
                mid = [x for x in f[z].split('/') if 'R0' in x][0]
                opath = opath_root+mid+'_'+cmp+'_state2/'
                os.makedirs(opath, exist_ok=True)
            
                oname = opath + f[z].split('/')[-1].replace('RGB','')
                print(f'nibo oname: {oname}')
                nib.save(newnibo, oname)

                del model
                

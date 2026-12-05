#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Sep 10 19:39:19 2024

@author: charissa
"""
import logging
import os
import sys

import nibabel as nib
import numpy as np
import torch

from monai.inferers import SlidingWindowInferer

from numpy.lib import recfunctions as rfn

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
#plt.rcParams["figure.figsize"] = plt.rcParamsDefault["figure.figsize"]

from numpy.lib import recfunctions as rfn
#%%
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.version.cuda)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device
#%%
mid_ls = []
with open('/disk/charissa/ISH_reg_pipeline/data/0mids_w_bls.txt','r') as f:
    for line in f:
        mid_ls.append(line.split('\n')[0])
mid_ls[4], len(mid_ls)

# prepare files for inference:
inf_idir_ls = []    
for mid in mid_ls:
#for mid in ['R00_0329','R04_0369','R08_0383','R08_0384','R08_0390','R08_0447','R08_0450','R08_0451','R08_0452','R08_0465','R08_0466','R08_0469','R08_0472','R08_0475','R08_0478','R08_0479','R08_0513','R08_0514','R08_0585','R08_0589','R08_0614','R08_0678','R08_0680','R08_0681','R08_0686','R08_0687',]:
    test_im_root = '/disk/charissa/ISH_reg_pipeline/data/'+mid+'/out/'
    dir_ls = sorted([os.path.join(test_im_root, x) + '/3/rgb/' for x in os.listdir(test_im_root) if '_gene' in x])
    inf_idir_ls.extend(dir_ls)
print(inf_idir_ls[:5])
#%% DEFINE MODELS

#%%  encoder and decoder from UNet

def convbnrelu2(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding='same', bias=True),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(), 
    )

def convbnrelu2_T(in_channels, out_channels):
    return nn.Sequential(
        nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, bias=True),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(), 
    )

class unet_encoder(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, init_features=16):  #64
        super(unet_encoder, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.init_features = init_features
        
        self.conv_down1 = convbnrelu2(in_channels, init_features)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # not sure if this is right    
        self.conv_down2 = convbnrelu2(init_features, init_features*2)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # not sure if this is right    
        
        self.bottleneck = convbnrelu2(init_features*2, init_features*4)  #fc per channel, kernel size=1, reduces params
    
    def forward(self, x):
        enc1 = self.conv_down1(x)
        
        enc2 = self.conv_down2(self.maxpool1(enc1))
        bottleneck = self.bottleneck(self.maxpool2(enc2))
        
        return bottleneck#, enc_list

class unet_decoder(nn.Module):
    def __init__(self, init_features=16, out_channels=1):  #64
        super(unet_decoder, self).__init__()
    
        #self.convT2 = nn.ConvTranspose2d(init_features*4, init_features*2, kernel_size=2, stride=2, bias=True)
        self.convT2 = convbnrelu2_T(init_features*4, init_features*2)
        self.conv_up2 = convbnrelu2(init_features*2, init_features*2)
        
        
        #self.convT1 = nn.ConvTranspose2d(init_features*2, init_features, kernel_size=2, stride=2, bias=True)
        self.convT1 = convbnrelu2_T(init_features*2, init_features)
        self.conv_up1 = convbnrelu2(init_features, init_features)   
        
        #init_features =16
        #out_channels=1
        self.final_layer = nn.Conv2d(init_features, out_channels, kernel_size=1)

    def forward(self, bottleneck):
        
        dec2 = self.convT2(bottleneck)
        dec2 = self.conv_up2(dec2)
        
        dec1 = self.convT1(dec2)
        dec1 = self.conv_up1(dec1)
        
        out = self.final_layer(dec1)
        out = torch.sigmoid(out)
        
        return(out)

#%% class SegModel(pl.LightningModule):  lsup + lcontr
#from pytorch_lightning.trainer.supporters import CombinedLoader
from IPython.display import clear_output

class SegModel(nn.Module):

    def __init__(self):
        super(SegModel, self).__init__()

        self.hidden_dim = 32
        self.bottleneck_ch = 64
        self.bottleneck_w = 24
        self.bottleneck_h = 24
    
        self.encoder = unet_encoder(in_channels=3, out_channels=1, init_features=16)  #64
        self.decoder = unet_decoder(init_features=16, out_channels=1)  #64

    
    def forward(self, x):        
        bottleneck = self.encoder(x)
        preds = self.decoder(bottleneck)
        #print(f'bottleneck: {bottleneck.shape}, preds: {preds.shape}')
        return (bottleneck, preds)
#%%  LOAD ALL MODELS
run_dir = '/home/username/shimogori/shimogori_adult/segmentation/contrastive_learning/OUTPUTS/models/20240617_nopretrain_reweighted1/'
#run_dir = '/home/username/shimogori/shimogori_adult/segmentation/contrastive_learning/OUTPUTS/models/20240617_nopretrain_reweighted2/'

models_f = sorted(glob.glob(run_dir+'*_best_statedict.pt'))
len(models_f), models_f

# load all models
pth_dict = dict()
for f in range(len(models_f)):  # for each model
    
    #pth = torch.load(models_f[f])
    pth = torch.load(models_f[f], map_location=torch.device('cpu'))
    
    identifier = models_f[f].split('/')[-1]
    print(f'key: {identifier}')

    pth_dict[identifier] = pth

    del pth
    
#%%  INFERENCE
# for nibs
ttt = transforms.ToTensor()

odir = '/disk/charissa/ISH_reg_pipeline/segs2024/'

for i in range(189,len(inf_idir_ls)):
    #i=-1
    f = sorted(glob.glob(inf_idir_ls[i]+'*imgRGB*.nii.gz'))
    
    for z in range(len(f)):
        #z = 60
        og_nibo = nib.load(f[z])
        im = np.asanyarray(og_nibo.dataobj)
        im = rfn.structured_to_unstructured(im)
        im = ttt(im)
        im = torch.unsqueeze(im,0)
        im = im.to(device)
        
        
        for model_id in pth_dict:
            clear_output(wait=True)
            print(model_id)
            pth = pth_dict[model_id]
            model = SegModel().to(device)
            model.load_state_dict(pth['model_state_dict'])
        
        
            ######### for naming ########
            date = model_id.split('_')[0][:-2]
            pre_flag = model_id.split('_')[1]+'_'+model_id.split('_')[4]
            sub1_name = date+'_contrastive_'+pre_flag
            
            sub2_name = model_id.split('_maxepochs')[0]
            
            opath_root = odir+sub1_name+'/'+sub2_name+'/'
            os.makedirs(opath_root, exist_ok=True)
            
            #print(f'opath_root: {opath_root}')
            ################################
            
            _,pred = model(im)#sliding_window_inference(im, roi_size=800, sw_batch_size=1, predictor=model)
            pred = torch.sigmoid(pred)
        
        
            if z == 50:
                
                plt.subplot(121)
                plt.imshow(torch.permute(im.detach().cpu()[0], (1,2,0)))
                plt.subplot(122)
                plt.imshow(pred[0,0].detach().cpu())
                plt.title(model_id)
                plt.tight_layout()
                plt.show()
            
            newnibo = nib.Nifti1Image(pred[0,0].detach().cpu().numpy(), og_nibo.affine)
            
            # naming
            cmp = [x for x in f[z].split('/') if '_gene' in x][0]
            mid = [x for x in f[z].split('/') if 'R0' in x][0]
            opath = opath_root+mid+'_'+cmp+'_state2/'
            os.makedirs(opath, exist_ok=True)
            
            oname = opath + f[z].split('/')[-1].replace('RGB','')
            print(f'nibo oname: {oname}')
            nib.save(newnibo, oname)

            del model
                

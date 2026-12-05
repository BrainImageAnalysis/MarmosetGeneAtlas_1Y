# -*- coding: utf-8 -*-
import time
import numpy as np
import random
import math
import json
import torch
from datetime import datetime
import os
from . import tools as tls
from .patchwork import pw_model,pw
from . import patching as pch
#from .networks import simple_ND_UNET,simple_ND_Encoder,simple_ND_Regnet
import torch.nn.functional as F
from .layers import ND_OPS
from monai.losses import GlobalMutualInformationLoss,LocalNormalizedCrossCorrelationLoss


class DPW_LNCC(torch.nn.Module):
    def __init__(self,kernel_size=9):
        super().__init__()
        self.loss_LNCC_MONAI_red_none = LocalNormalizedCrossCorrelationLoss(kernel_size=kernel_size,reduction="none")
    
    def forward(self,pred_patch,target_patch,scale,patch_Mask,eps=0.001):
        l = self.loss_LNCC_MONAI_red_none(pred_patch,target_patch)
        patch_Mask_b = torch.clamp(patch_Mask,min=eps)
        weight = patch_Mask_b/patch_Mask_b.sum(dim=(1,2,3,4),keepdim=True)
        
        
        return (l*weight).sum()/weight.shape[0]


class LocalMutualInformationLoss(GlobalMutualInformationLoss):
    def __init__(self,parcellation=4,*args, **kwargs):
        
        super().__init__(*args, **kwargs)
        
        self.parcellation = parcellation
        
    def unfold(self,t,parcelation):
        dim = len(t.shape) - 2
        patch_s = t.shape[-1]
        sub_patch_size = patch_s // parcelation 
        if dim == 3:
            t_ = t.unfold(2,sub_patch_size,sub_patch_size).unfold(3,sub_patch_size,sub_patch_size).unfold(4,sub_patch_size,sub_patch_size).reshape([t.shape[0],t.shape[1],parcelation**3,sub_patch_size,sub_patch_size,sub_patch_size])#.shape
            patches = torch.permute(t_,[2,0,1,3,4,5]).reshape([t_.shape[0]*parcelation**3,t_.shape[1],sub_patch_size,sub_patch_size,sub_patch_size])
        else:
            t_ = t.unfold(2,sub_patch_size,sub_patch_size).unfold(3,sub_patch_size,sub_patch_size).reshape([t.shape[0],t.shape[1],parcelation**2,sub_patch_size,sub_patch_size])#.shape
            patches = torch.permute(t_,[2,0,1,3,4]).reshape([t_.shape[0]*parcelation**2,t_.shape[1],sub_patch_size,sub_patch_size])
        return patches
    
    def forward(self,pred, target):
       
        pred_patches = self.unfold(pred,self.parcellation )
        target_patches = self.unfold(target,self.parcellation ) 
        
        
        return super().forward(pred_patches,target_patches)
    
    
    
class NCCLoss_old(torch.nn.Module):
    
    '''
    normalized cross-correlation loss function
    '''    
    
    def __init__(self, is_tensor=False):
        
        super().__init__()

        self.is_tensor = is_tensor
        
    def forward(self, y_true, y_pred):
        
        nominator = ((y_true - y_true.mean()) * (y_pred - y_pred.mean())).mean()
        
        denominator = y_true.std() * y_pred.std()
        
        
        cc = (nominator + 1e-6) / (denominator + 1e-6)  
        cc = torch.clamp(cc, 0, 1)  
        
        if self.is_tensor==True:
        
            return -cc
            
        else:

            return -torch.mean(cc)   
        
class NCCLoss(torch.nn.Module):
    
    '''
    normalized cross-correlation loss function
    '''    
    
    def __init__(self, is_tensor=False,per_batch=True):
        
        super().__init__()

        self.is_tensor = is_tensor
        self.per_batch = per_batch
        
    def forward(self, y_true, y_pred):
        
        dim = len(y_true.shape) - 2
        assert(dim in [2,3])
        spatial_dims = (2,3,4) if dim == 3 else (2,3)
        
#        nominator = ((y_true - y_true.mean(dim=spatial_dims)) * (y_pred - y_pred.mean(dim=spatial_dims))).mean(dim=spatial_dims)
#        denominator = y_true.std(dim=spatial_dims) * y_pred.std(dim=spatial_dims)
        
        if self.per_batch:
            nominator = ((y_true - y_true.mean(dim=spatial_dims,keepdims = True)) * (y_pred - y_pred.mean(dim=spatial_dims,keepdims = True))).mean(dim=spatial_dims)
            denominator = y_true.std(dim=spatial_dims) * y_pred.std(dim=spatial_dims)
        else:
            nominator = ((y_true - y_true.mean()) * (y_pred - y_pred.mean())).mean()
            denominator = y_true.std() * y_pred.std()
        
        cc = (nominator + 1e-6) / (denominator + 1e-6)  
        cc = torch.clamp(cc, 0, 1)  
      #  print(cc.shape)
        if self.is_tensor==True:
        
            return -cc
            
        else:
            
            return -torch.mean(cc)         



class MyNCCLoss(torch.nn.Module):
    
    '''
    normalized cross-correlation loss function
    '''    
    
    def __init__(self, is_tensor=False):
        
        super().__init__()

        self.is_tensor = is_tensor
        
    def forward(self, y_true, y_pred):
        
        nominator = ((y_true - y_true.mean()) * (y_pred - y_pred.mean())).mean()
        
        denominator = y_true.std() * y_pred.std()
        
        cc = (nominator + 1e-6) / (denominator + 1e-6)  
     #   cc = torch.clamp(cc, 0, 1)  
        
        if self.is_tensor==True:
        
            return -cc
            
        else:

            return -torch.mean(cc)   
        
        
class LNCCLoss(torch.nn.Module):
    
    '''
    local normalized cross-correlation loss function
    '''

    def __init__(self, 
                 win=(9, 9, 9),
                 n_channels=1,
                 is_tensor=False):
        
        super().__init__()
        
        self.is_tensor = is_tensor
        self.win = win
        self.n_channels = n_channels
        self.win_size = np.prod(win)*self.n_channels
        self.ndims = len(win)
        
        self.conv = getattr(torch.nn, 'Conv%dd' % self.ndims)(n_channels, 1, self.win, stride=1, padding='same', padding_mode='replicate', bias=False)
        
        with torch.no_grad():
            
            torch.nn.init.ones_(self.conv.weight)
                    
        for param in self.conv.parameters():
            
            param.requires_grad = False
            
    def forward(self, y_true, y_pred):
        
        if y_true.device != self.conv.weight.device:
            self.conv = self.conv.to(device=y_true.device)
            
        true_sum = self.conv(y_true) / self.win_size
        pred_sum = self.conv(y_pred) / self.win_size    
                
        true_cent = y_true - true_sum
        pred_cent = y_pred - pred_sum
        
        nominator = self.conv(true_cent * pred_cent)
        nominator = nominator * nominator
                
        denominator = self.conv(true_cent * true_cent) * self.conv(pred_cent * pred_cent)
        
        cc = (nominator + 1e-6) / (denominator + 1e-6)  
        cc = torch.clamp(cc, 0, 1)  
        
        if self.is_tensor==True:
        
            return -cc
            
        else:

            return -torch.mean(cc)   
        
        

class MyLNCCLoss(torch.nn.Module):
    
    '''
    local normalized cross-correlation loss function
    '''

    def __init__(self, 
                 win=(9, 9, 9),
                 n_channels=1,
                 is_tensor=False,
                 mode = "replicate"):
        
        super().__init__()
        
        self.is_tensor = is_tensor
        self.win = win
        self.n_channels = n_channels
        self.win_size = np.prod(win)*self.n_channels
        self.ndims = len(win)
        self.mode = mode
        
        self.conv = getattr(torch.nn, 'Conv%dd' % self.ndims)(n_channels, 1, self.win, stride=1, padding="same", padding_mode='replicate', bias=False)
        #self.conv = getattr(torch.nn, 'Conv%dd' % self.ndims)(n_channels, 1, self.win, stride=1, padding="same", padding_mode='border', bias=False)
        
        with torch.no_grad():
            
            torch.nn.init.ones_(self.conv.weight)
                    
        for param in self.conv.parameters():
            
            param.requires_grad = False

        self.kernel_volume = None
            
    def forward(self, y_true, y_pred):

        if y_true.device != self.conv.weight.device:
            self.conv = self.conv.to(device=y_true.device)

        if False:
        
            if self.kernel_volume is None or (tls.tt(self.kernel_volume.shape)!=tls.tt(y_true.shape)).any():
                self.kernel_volume = torch.ones_like(y_true)
                self.kernel_volume = self.conv(self.kernel_volume)
    
            if y_true.device != self.kernel_volume.device:
                self.kernel_volume = self.kernel_volume.to(device=y_true.device)
            
            
            true_sum = self.conv(y_true) / self.kernel_volume
            pred_sum = self.conv(y_pred) / self.kernel_volume
        else:
            true_sum = self.conv(y_true) / self.win_size 
            pred_sum = self.conv(y_pred) / self.win_size 
       
                
        true_cent = y_true - true_sum
        pred_cent = y_pred - pred_sum
        
        nominator = self.conv(true_cent * pred_cent)
        sign = torch.sign(nominator)/2.
        nominator = nominator * nominator
                
        denominator = self.conv(true_cent * true_cent) * self.conv(pred_cent * pred_cent)
        #denominator = torch.sqrt(self.conv(true_cent * true_cent) * self.conv(pred_cent * pred_cent))
      
        self.sign = sign
        cc = sign * ((nominator + 1e-6) / (denominator + 1e-6)) + 0.5
        #cc =  (nominator + 1e-6) / (denominator + 1e-6) 
        #print(cc.amin(),"  ",cc.amax())
        
        mask = torch.logical_and(y_true.abs()>1e-6,
                                 y_pred.abs()>1e-6)
        
        return -(cc.view([-1])[mask.view([-1])]).mean()
        #cc = torch.clamp(cc, 0, 1)  
        
        if self.mode == "valid":
            b = tls.tt(self.win)//2
            if self.ndims == 3:
                cc = cc[:,:,b[0]:-b[0],b[1]:-b[1],b[2]:-b[2]]
            elif self.ndims == 2:
                cc = cc[:,:,b[0]:-b[0],b[1]:-b[1]]
            else:
                raise NotImplementedError()
        
        if self.is_tensor==True:
        
            return -cc
            
        else:

            return -torch.mean(cc)   
        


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
import torch.nn.functional as F
from . import registration_multibatch as reg

import torch.nn as nn
import torch.nn.functional as F

from torch.nn import Conv2d, Conv3d, BatchNorm2d, BatchNorm3d, ReLU, Dropout, Sequential, MaxPool2d, MaxPool3d, Upsample, ConvTranspose2d, ConvTranspose3d, InstanceNorm2d, InstanceNorm3d





class my_VMORPH_model(pw_model):
    def __init__(self, 
                  # these parameters will be filled in by patchwork
                  in_channels_img,
                  in_channels_features,
                  out_channels,
                  dim,
                  patchwork_info,
                  patch_size,
                  name,
                  type_id="",
                  # from here we can add our own parameters
                  network_type = "voxel_morph",
                  parameters = {},
                  ):
            super().__init__(in_channels_img,
                  in_channels_features,
                  out_channels,
                  dim,
                  patchwork_info,
                  patch_size)
            
            self.patch_size_t = tls.tt(patch_size)
            self.patchwork_info = patchwork_info
            self.dim = dim
            self.fwd = reg.reg_forward_class()
            self.type_id = type_id
            
            print("hello6")
            
            if network_type == "voxel_morph":
                self.model = voxel_unet(
                             input_size=patch_size,#,#.tolist(),
                             n_inputs=in_channels_img,
                             n_outputs=out_channels,
                             **parameters)
                
            elif network_type == "dvoxel_morph":
                self.model = diff_voxel_unet(
                             input_size=patch_size,#.tolist(),
                             n_inputs=in_channels_img,
                             n_outputs=out_channels,
                             **parameters)
                
            elif network_type == "dvoxel_morph2":
                self.model = diff_voxel_2unet(
                             input_size=patch_size,#.tolist(),
                             n_inputs=in_channels_img,
                             n_outputs=out_channels,
                             **parameters)
                
            else:
                raise NotImplementedError()
            
            
        #    self.wrapper = Wrapper(self) 
            
            print("Michal's voxel morph: "+network_type)
            self.debug_patches = {}
            self.debug_delta = {}
    
        
    def forward(self, patches_img,
                      patches_features,
                      A_world,
                      A_p2p,
                      voxel_resolution,
                      scale,
                      channel_map,
                      verbosity=0,
                      extra_params=None):
        
        return self.fwd.reg_forward(self, 
                        patches_img, 
                        patches_features, 
                        A_world, 
                        A_p2p, 
                        voxel_resolution, 
                        scale, 
                        channel_map,
                        verbosity,
                        extra_params)
    


class SpatialTransformer(nn.Module):
    """
    
    N-D Spatial Transformer
    
    https://github.com/voxelmorph/voxelmorph/blob/dev/voxelmorph/torch/layers.py
    
    """

    def __init__(self, size, mode='bilinear', padding_mode='border'):
    
        super().__init__()

        self.mode = mode
        self.padding_mode = padding_mode

        # create sampling grid
        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors)
        grid = torch.stack(grids)
        grid = torch.unsqueeze(grid, 0)
        grid = grid.type(torch.FloatTensor)

        # registering the grid as a buffer cleanly moves it to the GPU, but it also
        # adds it to the state dict. this is annoying since everything in the state dict
        # is included when saving weights to disk, so the model files are way bigger
        # than they need to be. so far, there does not appear to be an elegant solution.
        # see: https://discuss.pytorch.org/t/how-to-register-buffer-without-polluting-state-dict
        
        self.register_buffer('grid', grid)

    def forward(self, src, flow):
    
        # new locations
        new_locs = self.grid + flow
        shape = flow.shape[2:]

        # need to normalize grid values to [-1, 1] for resampler
        
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        # move channels dim to last position
        # also not sure why, but the channels need to be reversed
        
        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]

        return torch.nn.functional.grid_sample(src, new_locs, align_corners=True, mode=self.mode, padding_mode=self.padding_mode)
    
################################################################################################################################    
    
class conv_norm_relu(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size, drop_out=0, n_dim=2, norm_type=None, **kwargs):
        
        super(conv_norm_relu, self).__init__()

        conv = getattr(nn, 'Conv%dd' % n_dim)
        
        if norm_type=='batch':
            
            norm = getattr(nn, 'BatchNorm%dd' % n_dim)
            
        elif norm_type=='instance':
            
            norm = getattr(nn, 'InstanceNorm%dd' % n_dim)        
            
        if norm_type==None:
            
            self.mod = Sequential(conv(in_channels, out_channels, kernel_size, padding='same'),
                                  Dropout(drop_out),
                                  ReLU(),
                                  conv(out_channels, out_channels, kernel_size, padding='same'),
                                  Dropout(drop_out),
                                  ReLU())            
            
        else:
            

            self.mod = Sequential(conv(in_channels, out_channels, kernel_size, padding='same'),
                                  Dropout(drop_out),
                                  norm(out_channels),
                                  ReLU(),
                                  conv(out_channels, out_channels, kernel_size, padding='same'),
                                  Dropout(drop_out),
                                  norm(out_channels),
                                  ReLU())
        
    def forward(self, x):
        
        x = self.mod(x)
                
        return x    
    
class voxel_unet(nn.Module):

    def __init__(self, 
                 input_size=(256, 256),
                 n_inputs=3,
                 n_outputs=3,
                 encoder_filters = [16, 32, 32, 32],
                 decoder_filters = [32, 32, 32, 32, 32, 16, 16],
                 kernel_size=3,
                 drop_out=0,
                 norm_type=None):
    
        super().__init__()
        
        self.input_size = input_size
        
        n_dim = len(input_size)
        
        self.pooling = getattr(nn, 'MaxPool%dd' % n_dim)(2)
        self.transpose = getattr(nn, 'ConvTranspose%dd' % n_dim)

        self.e_1 = conv_norm_relu(n_inputs, encoder_filters[0], kernel_size, drop_out, n_dim, norm_type)
        self.e_2 = conv_norm_relu(encoder_filters[0], encoder_filters[1], kernel_size, drop_out, n_dim, norm_type)
        self.e_3 = conv_norm_relu(encoder_filters[1], encoder_filters[2], kernel_size, drop_out, n_dim, norm_type)
        self.e_4 = conv_norm_relu(encoder_filters[2], encoder_filters[3], kernel_size, drop_out, n_dim, norm_type)

        self.mid = conv_norm_relu(encoder_filters[3], decoder_filters[0], kernel_size, drop_out, n_dim, norm_type)

        self.t_4 = self.transpose(decoder_filters[0], decoder_filters[0], kernel_size=2, stride=2)
        self.d_4 = conv_norm_relu(decoder_filters[0]+encoder_filters[3], decoder_filters[1], kernel_size, drop_out, n_dim, norm_type)
        
        self.t_3 = self.transpose(decoder_filters[1], decoder_filters[1], kernel_size=2, stride=2)
        self.d_3 = conv_norm_relu(decoder_filters[1]+encoder_filters[2], decoder_filters[2], kernel_size, drop_out, n_dim, norm_type)
        
        self.t_2 = self.transpose(decoder_filters[2], decoder_filters[2], kernel_size=2, stride=2)
        self.d_2 = conv_norm_relu(decoder_filters[2]+encoder_filters[1], decoder_filters[3], kernel_size, drop_out, n_dim, norm_type)       
        
        self.t_1 = self.transpose(decoder_filters[3], decoder_filters[3], kernel_size=2, stride=2)
        self.d_1 = conv_norm_relu(decoder_filters[3]+encoder_filters[0], decoder_filters[4], kernel_size, drop_out, n_dim, norm_type)             
                
        self.d_00 = conv_norm_relu(decoder_filters[4], decoder_filters[5], kernel_size, drop_out, n_dim, norm_type)
        self.d_01 = conv_norm_relu(decoder_filters[5], decoder_filters[6], kernel_size, drop_out, n_dim, norm_type)
        
        self.d_end = getattr(nn, 'Conv%dd' % n_dim)(decoder_filters[6], n_outputs, 1, padding='same')
                    
    def forward(self, x,dummy):
        
        x_1 = self.e_1(x)
        x_1_pool = self.pooling(x_1)
        
        x_2 = self.e_2(x_1_pool)
        x_2_pool = self.pooling(x_2)
        
        x_3 = self.e_3(x_2_pool)
        x_3_pool = self.pooling(x_3)
        
        x_4 = self.e_4(x_3_pool)
        x_4_pool = self.pooling(x_4)
        
        x_mid = self.mid(x_4_pool)
        
        x_5 = self.t_4(x_mid)
        
        x_5 = torch.cat([x_5, x_4], 1)
        x_5 = self.d_4(x_5)
        
        x_6 = self.t_3(x_5)
        x_6 = torch.cat([x_6, x_3], 1)
        x_6 = self.d_3(x_6)
        
        x_7 = self.t_2(x_6)
        x_7 = torch.cat([x_7, x_2], 1)
        x_7 = self.d_2(x_7)        
        
        x_8 = self.t_1(x_7)
        x_8 = torch.cat([x_8, x_1], 1)
        x_8 = self.d_1(x_8)
        
        x_9 = self.d_00(x_8)
        x_10 = self.d_01(x_9)
        
        flow = self.d_end(x_10)  
        
        return flow
    

class diff_voxel_unet(nn.Module):

    def __init__(self, 
                 input_size=(256, 256),
                 n_inputs=3,
                 n_outputs=3,
                 encoder_filters = [16, 32, 32, 32],
                 decoder_filters = [32, 32, 32, 32, 32, 16, 16],
                 kernel_size=3,
                 drop_out=0,
                 int_steps=7,
                 norm_type=None):
    
        super().__init__()
        
        self.int_steps = int_steps
        self.scale = 1.0 / (2 ** self.int_steps)
        self.transformer = SpatialTransformer(input_size)
        
        self.input_size = input_size
        n_dim = len(input_size)
        
        self.pooling = getattr(nn, 'MaxPool%dd' % n_dim)(2)
        self.transpose = getattr(nn, 'ConvTranspose%dd' % n_dim)

        self.e_1 = conv_norm_relu(n_inputs, encoder_filters[0], kernel_size, drop_out, n_dim, norm_type)
        self.e_2 = conv_norm_relu(encoder_filters[0], encoder_filters[1], kernel_size, drop_out, n_dim, norm_type)
        self.e_3 = conv_norm_relu(encoder_filters[1], encoder_filters[2], kernel_size, drop_out, n_dim, norm_type)
        self.e_4 = conv_norm_relu(encoder_filters[2], encoder_filters[3], kernel_size, drop_out, n_dim, norm_type)

        self.mid = conv_norm_relu(encoder_filters[3], decoder_filters[0], kernel_size, drop_out, n_dim, norm_type)

        self.t_4 = self.transpose(decoder_filters[0], decoder_filters[0], kernel_size=2, stride=2)
        self.d_4 = conv_norm_relu(decoder_filters[0]+encoder_filters[3], decoder_filters[1], kernel_size, drop_out, n_dim, norm_type)
        
        self.t_3 = self.transpose(decoder_filters[1], decoder_filters[1], kernel_size=2, stride=2)
        self.d_3 = conv_norm_relu(decoder_filters[1]+encoder_filters[2], decoder_filters[2], kernel_size, drop_out, n_dim, norm_type)
        
        self.t_2 = self.transpose(decoder_filters[2], decoder_filters[2], kernel_size=2, stride=2)
        self.d_2 = conv_norm_relu(decoder_filters[2]+encoder_filters[1], decoder_filters[3], kernel_size, drop_out, n_dim, norm_type)       
        
        self.t_1 = self.transpose(decoder_filters[3], decoder_filters[3], kernel_size=2, stride=2)
        self.d_1 = conv_norm_relu(decoder_filters[3]+encoder_filters[0], decoder_filters[4], kernel_size, drop_out, n_dim, norm_type)             
                
        self.d_00 = conv_norm_relu(decoder_filters[4], decoder_filters[5], kernel_size, drop_out, n_dim, norm_type)
        self.d_01 = conv_norm_relu(decoder_filters[5], decoder_filters[6], kernel_size, drop_out, n_dim, norm_type)
        
        self.d_end = getattr(nn, 'Conv%dd' % n_dim)(decoder_filters[6], n_outputs, 1, padding='same')
                    
    def forward(self, x,dummy):
        
        x_1 = self.e_1(x)
        x_1_pool = self.pooling(x_1)
        
        x_2 = self.e_2(x_1_pool)
        x_2_pool = self.pooling(x_2)
        
        x_3 = self.e_3(x_2_pool)
        x_3_pool = self.pooling(x_3)
        
        x_4 = self.e_4(x_3_pool)
        x_4_pool = self.pooling(x_4)
        
        x_mid = self.mid(x_4_pool)
        
        x_5 = self.t_4(x_mid)
        
        x_5 = torch.cat([x_5, x_4], 1)
        x_5 = self.d_4(x_5)
        
        x_6 = self.t_3(x_5)
        x_6 = torch.cat([x_6, x_3], 1)
        x_6 = self.d_3(x_6)
        
        x_7 = self.t_2(x_6)
        x_7 = torch.cat([x_7, x_2], 1)
        x_7 = self.d_2(x_7)        
        
        x_8 = self.t_1(x_7)
        x_8 = torch.cat([x_8, x_1], 1)
        x_8 = self.d_1(x_8)
        
        x_9 = self.d_00(x_8)
        x_10 = self.d_01(x_9)
        
        flow = self.d_end(x_10)  
        
        pos_flow = flow * self.scale
        #neg_flow = -flow * self.scale      
        
        for _ in range(self.int_steps):
            
            pos_flow = pos_flow + self.transformer(pos_flow, pos_flow)
        #    neg_flow = neg_flow + self.transformer(neg_flow, neg_flow)       
        
        return pos_flow#, neg_flow
    

class diff_voxel_2unet(nn.Module):

    def __init__(self, 
                 input_size=(256, 256),
                 n_inputs=3,
                 n_outputs=3,
                 encoder_filters = [16, 32, 32, 32],
                 decoder_filters = [32, 32, 32, 32, 32, 16, 16],
                 kernel_size=3,
                 drop_out=0,
                 int_steps=7,
                 norm_type=None):
    
        super().__init__()
        
        self.int_steps = int_steps
        self.scale = 1.0 / (2 ** self.int_steps)
        self.transformer = SpatialTransformer(input_size)
        
        self.input_size = input_size
        n_dim = len(input_size)
        
        self.pooling = getattr(nn, 'MaxPool%dd' % n_dim)(2)
        self.transpose = getattr(nn, 'ConvTranspose%dd' % n_dim)

        self.e1_1 = conv_norm_relu(n_inputs//2, encoder_filters[0], kernel_size, drop_out, n_dim, norm_type)
        self.e1_2 = conv_norm_relu(encoder_filters[0], encoder_filters[1], kernel_size, drop_out, n_dim, norm_type)
        self.e1_3 = conv_norm_relu(encoder_filters[1], encoder_filters[2], kernel_size, drop_out, n_dim, norm_type)
        self.e1_4 = conv_norm_relu(encoder_filters[2], encoder_filters[3], kernel_size, drop_out, n_dim, norm_type)
        
        self.e2_1 = conv_norm_relu(n_inputs//2, encoder_filters[0], kernel_size, drop_out, n_dim, norm_type)
        self.e2_2 = conv_norm_relu(encoder_filters[0], encoder_filters[1], kernel_size, drop_out, n_dim, norm_type)
        self.e2_3 = conv_norm_relu(encoder_filters[1], encoder_filters[2], kernel_size, drop_out, n_dim, norm_type)
        self.e2_4 = conv_norm_relu(encoder_filters[2], encoder_filters[3], kernel_size, drop_out, n_dim, norm_type)

        self.mid = conv_norm_relu(encoder_filters[3]*2, decoder_filters[0], kernel_size, drop_out, n_dim, norm_type)

        self.t_4 = self.transpose(decoder_filters[0], decoder_filters[0], kernel_size=2, stride=2)
        self.d_4 = conv_norm_relu(decoder_filters[0], decoder_filters[1], kernel_size, drop_out, n_dim, norm_type)
        
        self.t_3 = self.transpose(decoder_filters[1], decoder_filters[1], kernel_size=2, stride=2)
        self.d_3 = conv_norm_relu(decoder_filters[1], decoder_filters[2], kernel_size, drop_out, n_dim, norm_type)
        
        self.t_2 = self.transpose(decoder_filters[2], decoder_filters[2], kernel_size=2, stride=2)
        self.d_2 = conv_norm_relu(decoder_filters[2], decoder_filters[3], kernel_size, drop_out, n_dim, norm_type)       
        
        self.t_1 = self.transpose(decoder_filters[3], decoder_filters[3], kernel_size=2, stride=2)
        self.d_1 = conv_norm_relu(decoder_filters[3], decoder_filters[4], kernel_size, drop_out, n_dim, norm_type)             
                
        #self.d_00 = conv_norm_relu(decoder_filters[4], decoder_filters[5], kernel_size, drop_out, n_dim, norm_type)
        #self.d_01 = conv_norm_relu(decoder_filters[5], decoder_filters[6], kernel_size, drop_out, n_dim, norm_type)
        self.d_00 = conv_norm_relu(decoder_filters[4], decoder_filters[5], kernel_size, drop_out, n_dim)
        self.d_01 = conv_norm_relu(decoder_filters[5], decoder_filters[6], kernel_size, drop_out, n_dim)
        
        self.d_end = getattr(nn, 'Conv%dd' % n_dim)(decoder_filters[6], n_outputs, 1, padding='same')
                    
        print("slitmorph")
    def forward(self, x,dummy):
        
        x1_1 = self.e1_1(x[:,:x.shape[1]//2,...])
        x1_1_pool = self.pooling(x1_1)
        
        x2_1 = self.e2_1(x[:,x.shape[1]//2:,...])
        x2_1_pool = self.pooling(x2_1)
        
        
        x1_2 = self.e1_2(x1_1_pool)
        x1_2_pool = self.pooling(x1_2)
        
        x2_2 = self.e2_2(x2_1_pool)
        x2_2_pool = self.pooling(x2_2)
        
        
        x1_3 = self.e1_3(x1_2_pool)
        x1_3_pool = self.pooling(x1_3)
        
        x2_3 = self.e2_3(x2_2_pool)
        x2_3_pool = self.pooling(x2_3)
        
        x1_4 = self.e1_4(x1_3_pool)
        x1_4_pool = self.pooling(x1_4)
        
        x2_4 = self.e2_4(x2_3_pool)
        x2_4_pool = self.pooling(x2_4)
        

        x_4_pool = torch.cat([x1_4_pool,x2_4_pool],dim=1)
        
        x_mid = self.mid(x_4_pool)
        
        x_5 = self.t_4(x_mid)
        
        #x_5 = torch.cat([x_5, x_4], 1)
        x_5 = self.d_4(x_5)
        
        x_6 = self.t_3(x_5)
        #x_6 = torch.cat([x_6, x_3], 1)
        x_6 = self.d_3(x_6)
        
        x_7 = self.t_2(x_6)
        #x_7 = torch.cat([x_7, x_2], 1)
        x_7 = self.d_2(x_7)        
        
        x_8 = self.t_1(x_7)
        #x_8 = torch.cat([x_8, x_1], 1)
        x_8 = self.d_1(x_8)
        
        x_9 = self.d_00(x_8)
        x_10 = self.d_01(x_9)
        
        flow = self.d_end(x_10)  
        
        pos_flow = flow * self.scale
        #neg_flow = -flow * self.scale      
        
        for _ in range(self.int_steps):
            
            pos_flow = pos_flow + self.transformer(pos_flow, pos_flow)
        #    neg_flow = neg_flow + self.transformer(neg_flow, neg_flow)       
        
        return pos_flow#, neg_flow    
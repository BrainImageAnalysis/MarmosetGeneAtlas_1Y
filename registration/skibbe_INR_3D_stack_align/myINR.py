
import imageio.v2 as imageio


import matplotlib.pyplot as plt
import matplotlib as mpl
dpi_default = mpl.rcParams['figure.dpi']
import math
import random
import sys
import os
import copy
import types
import nibabel as nib
import numpy as np
import glob
import pprint
from datetime import datetime
pp = pprint.PrettyPrinter(indent=2)

from IPython.display import clear_output

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
torch.set_printoptions(sci_mode=False)


#sys.path.append("/disk/skibbe/DATA/ISH_nora_adult/INR/")

from INR.libs.networks import SirenNet
from INR.libs.losses import NCCLoss, LNCCLoss, JacobianLossCoords
from INR.libs.data import load_mindboggle, make_coords_tensor, fast_trilinear_interpolation, MetricMonitor, VectorCoords, BlockCoords
from tqdm import tqdm


sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "skibbe_dpw", "dpw"))  # the pw library in this repository (was /home/skibbe/projects/dpw/)
from pw import tools as tls
from pw import patching as pch
from pw.dataloader import PWImageDataset,PW_collate_fn,PW_load_img
#from pw.networks import simple_ND_UNET,simple_ND_Encoder
from pw.patchwork import pw_model,pw
from pw.layers import ND_OPS
from pw.settings import pw_settings
from pw import augment as aug


class Siren(torch.nn.Module):
    def __init__(self, 
                 hidden_dim, 
                 hidden_n_layers, 
                 is_last_linear=False, 
                 mid_skip=True, 
                 input_omega_0=30.0, 
                 hidden_omega_0=30.0,
                 trainable_omega_0=False,
                 input_n_encoding_functions=0,
                 last_layer_weights_small=False,
                 ):

        super().__init__()
        self.xyz = SirenNet(input_dim=3, 
                                output_dim=3, 
                                hidden_dim=hidden_dim, 
                                hidden_n_layers=hidden_n_layers, 
                                last_layer_weights_small=last_layer_weights_small, 
                                is_last_linear=is_last_linear, 
                                input_n_encoding_functions=input_n_encoding_functions, 
                                input_omega_0=input_omega_0, 
                                hidden_omega_0=hidden_omega_0, 
                                trainable_omega_0=trainable_omega_0)

    def forward(self, coords):
        clone=False
    
        return self.xyz(coords,clone)
        

class StackSiren(torch.nn.Module):
    def __init__(self, 
                 hidden_dim, 
                 hidden_n_layers, 
                 is_last_linear=False, 
                 mid_skip=True, 
                 input_omega_0=30.0, 
                 hidden_omega_0=30.0,
                 trainable_omega_0=False,
                 input_n_encoding_functions=0,
                 last_layer_weights_small=False,
                 ):

        super().__init__()
        self.xy = SirenNet(input_dim=3, 
                                output_dim=2, 
                                hidden_dim=hidden_dim, 
                                hidden_n_layers=hidden_n_layers, 
                                last_layer_weights_small=last_layer_weights_small, 
                                is_last_linear=is_last_linear, 
                                input_n_encoding_functions=input_n_encoding_functions, 
                                input_omega_0=input_omega_0, 
                                hidden_omega_0=hidden_omega_0, 
                                trainable_omega_0=trainable_omega_0)
        self.z = SirenNet(input_dim=1, 
                                output_dim=1, 
                                hidden_dim=hidden_dim, 
                                hidden_n_layers=hidden_n_layers, 
                                last_layer_weights_small=last_layer_weights_small, 
                                is_last_linear=is_last_linear, 
                                input_n_encoding_functions=input_n_encoding_functions, 
                                input_omega_0=input_omega_0, 
                                hidden_omega_0=hidden_omega_0, 
                                trainable_omega_0=trainable_omega_0)

    def forward(self, coords):
        clone=False
    
        xy = self.xy(coords,clone)
        z = self.z(coords[...,1,None],clone)
        return torch.cat([xy[...,0,None],
                       z[...,0,None],
                      xy[...,1,None]],dim=-1)

class SplitStackSiren(torch.nn.Module):
    def __init__(self, 
                 hidden_dim, 
                 hidden_n_layers, 
                 is_last_linear=False, 
                 mid_skip=True, 
                 input_omega_0=30.0, 
                 hidden_omega_0=30.0,
                 trainable_omega_0=False,
                 input_n_encoding_functions=0,
                 last_layer_weights_small=False,
                 ):

        super().__init__()
        self.xy = SirenNet(input_dim=3, 
                                output_dim=2, 
                                hidden_dim=hidden_dim, 
                                hidden_n_layers=hidden_n_layers, 
                                last_layer_weights_small=last_layer_weights_small, 
                                is_last_linear=is_last_linear, 
                                input_n_encoding_functions=input_n_encoding_functions, 
                                input_omega_0=input_omega_0, 
                                hidden_omega_0=hidden_omega_0, 
                                trainable_omega_0=trainable_omega_0)
        self.z_left = SirenNet(input_dim=1, 
                                output_dim=1, 
                                hidden_dim=hidden_dim, 
                                hidden_n_layers=hidden_n_layers, 
                                last_layer_weights_small=last_layer_weights_small, 
                                is_last_linear=is_last_linear, 
                                input_n_encoding_functions=input_n_encoding_functions, 
                                input_omega_0=input_omega_0, 
                                hidden_omega_0=hidden_omega_0, 
                                trainable_omega_0=trainable_omega_0)
        self.z_right = SirenNet(input_dim=1, 
                                output_dim=1, 
                                hidden_dim=hidden_dim, 
                                hidden_n_layers=hidden_n_layers, 
                                last_layer_weights_small=last_layer_weights_small, 
                                is_last_linear=is_last_linear, 
                                input_n_encoding_functions=input_n_encoding_functions, 
                                  input_omega_0=input_omega_0, 
                                hidden_omega_0=hidden_omega_0, 
                                trainable_omega_0=trainable_omega_0)

    

    def forward(self, coords):
        clone=False 
        xy = self.xy(coords,clone)
        
        coords_z = coords[...,1,None]
        left = (coords_z>0).squeeze()
        #print(left.shape)
        #print(coords_z.shape)
        #print(coords_z[...,left,:].shape)
        
        z_l = self.z_left(coords_z[...,left,:],clone=False)
        z_r = self.z_right(coords_z[...,torch.logical_not(left),:],clone=False)
        #print(z_l.shape)
        #print(z_r.shape)
        coords_z_ = torch.zeros_like(coords_z)
        coords_z_[...,left,:] = z_l
        coords_z_[...,torch.logical_not(left),:] = z_r

        return torch.cat([xy[...,0,None],
                          coords_z_[...,0,None],
                          xy[...,1,None]],dim=-1)
        
        







def det_s(num_patches_per_scale,block_size,d,scale):
    d_ = d.reshape([num_patches_per_scale]+block_size+[3])    
    shape = d_.shape
    shape_tmp = [shape[0]*shape[2],shape[1],shape[3],shape[4]]
    
    d_ = d_.permute([0,2,1,3,4]).reshape(shape_tmp)
    warp_grad_x = tls.im_grad(d_[:,None,...,0])#/scale#/voxel_resolution[0]
    warp_grad_y = tls.im_grad(d_[:,None,...,2])#/scale#/voxel_resolution[1]
    jac = torch.cat([warp_grad_x.permute([0,2,3,1])[...,None],
                     warp_grad_y.permute([0,2,3,1])[...,None],
                    ],dim=4)
    det = torch.det(jac/scale)
    return det

def det_v(num_patches_per_scale,block_size,d,scale):
    d_ = d.reshape([num_patches_per_scale]+block_size+[3])
    warp_grad_x = tls.im_grad(d_[:,None,...,0])#/scale#/voxel_resolution[0]
    warp_grad_y = tls.im_grad(d_[:,None,...,1])#/scale#/voxel_resolution[1]
    warp_grad_z = tls.im_grad(d_[:,None,...,2])#/scale#/voxel_resolution[2]
    jac = torch.cat([warp_grad_x.permute([0,2,3,4,1])[...,None],
                     warp_grad_y.permute([0,2,3,4,1])[...,None],
                     warp_grad_z.permute([0,2,3,4,1])[...,None],
                    ],dim=5)

    det = torch.det(jac/scale)
    return det


#grad_smooth(DDF_m_array,num_patches_per_scale,block_size)
def grad_smooth(DDF_m_array,num_patches_per_scale,block_size):
    #c = tls.mm_At_l2l(target_coords.detach(),torch.inverse(target_pw.A_array_2_torch.to(device)))
    D = DDF_m_array.reshape([num_patches_per_scale]+block_size+[3])
    
    grad_x = tls.im_grad(D[:,None,...,0])#/scale
    grad_y = tls.im_grad(D[:,None,...,1])#/scale
    grad_z = tls.im_grad(D[:,None,...,2])#/scale

    gl = (grad_x**2).mean() +  (grad_y**2).mean() +  (grad_z**2).mean()

    return gl

def GOMI_predict_warp(net,X,At2m):
        DDF = net(X,clone=False)
        warp_mt = torch.add(DDF, X)
        warp_mm = tls.mm_At_l2l(warp_mt,At2m.to(device))[0,0,:,...]

        return warp_mt,warp_mm
        #warp_mt warp assuming that both images are in overlapping arrays
        #warp_m ; actual warp for the moving image

def inference(target_pw,net,eval_device):
    #net_device = net.device
    net = net.eval()
    net = net.to(eval_device)
    #At2m_ = At2m.to(eval_device)
    with torch.no_grad():
            chunk_size = 10000
            offset = 0
            X_t_array = tls.create_grid(target_pw.array_size,device=eval_device)*(tls.tt(target_pw.array_size,device=eval_device)-1)[None,None,None,]
            X_t_torch = tls.mm_At_l2l(X_t_array,target_pw.A_array_2_torch)[0,...]

            X_t_torch = X_t_torch.squeeze().to(eval_device, dtype=torch.float32).reshape([-1,3])
            num_coords = X_t_torch.shape[0]
            WARP = torch.zeros_like(X_t_torch)

            A_t2w = torch.inverse(target_pw.A_world_2_torch).to(eval_device)

            print(WARP.shape)
        
            while (offset < num_coords):
                
                stop = min(offset+chunk_size,num_coords)
                x = X_t_torch[offset:stop,:]
    
                warp_t_torch = net(x) + x
                WARP[offset:stop,:] =  tls.mm_At_l2l(warp_t_torch,A_t2w)
                
                offset += chunk_size

    net = net.train()
    return WARP.cpu()


def nimg8(img):
            img -= img.amin()
            img /= img.amax()
            return (img*255).numpy().astype(np.uint8)
    
def save_results(moving_pw,target_pw,warp,output_dir):

        
            
        moving_img = moving_pw.tensor[0,...].cpu()
        target_img = target_pw.tensor[0,...].cpu()

        WARP = warp.reshape([1,]+list(target_img.shape)+[3])
    
        temp_moved = pch.gather_patches(moving_img[None,...].to("cpu"),WARP)[0,0,...]

        WARP_g = tls.mm_At_l2l(WARP,torch.inverse(moving_pw.A_array_2_torch.cpu()))


        WARP_g = torch.round(WARP_g)
        torch.save(WARP_g[0,0,:,0,1],output_dir+"warp_g_slice_index.tar.gz")
    
        WARP_g = tls.mm_At_l2l(WARP_g,moving_pw.A_array_2_torch.cpu())
        WARP_g = torch.cat([WARP[...,0,None],WARP_g[...,1,None],WARP[...,2,None]],dim=-1)
        torch.save(WARP_g,output_dir+"warp_g.tar.gz")

        moving_img_z = torch.ones_like(moving_img)
        print(moving_img_z.shape)
        moving_img_z[...] = ((torch.arange(moving_img_z.shape[1]) % 2))[None,:,None]
        print(moving_img_z.amin(),"  ",moving_img_z.amax())
        temp_moved_z_g = pch.gather_patches(moving_img_z[None,...],WARP_g)[0,0,...]
    
        temp_moved_g = pch.gather_patches(moving_img[None,...].to("cpu"),WARP_g)[0,0,...]
    
        new_image = nib.Nifti1Image(nimg8(temp_moved_g), affine=target_pw.affine.cpu().transpose(1,0).numpy())
        nib.save(new_image,output_dir+"moved_g.nii.gz") 

        new_image = nib.Nifti1Image(nimg8(temp_moved_z_g), affine=target_pw.affine.cpu().transpose(1,0).numpy())
        nib.save(new_image,output_dir+"moved_z_g.nii.gz") 
        
        new_image = nib.Nifti1Image(nimg8(temp_moved), affine=target_pw.affine.cpu().transpose(1,0).numpy())
        nib.save(new_image,output_dir+"moved.nii.gz") 
        
        new_image = nib.Nifti1Image(nimg8(target_img), affine=target_pw.affine.cpu().transpose(1,0).numpy())
        nib.save(new_image,output_dir+"fixed.nii.gz") 

        new_image = nib.Nifti1Image(nimg8(moving_img), affine=moving_pw.affine.cpu().transpose(1,0).numpy())
        nib.save(new_image,output_dir+"moving.nii.gz")
        
       
        torch.save(WARP,output_dir+"warp.tar.gz") 
    

        return temp_moved,temp_moved_g


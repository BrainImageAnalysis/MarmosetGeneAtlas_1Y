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
import argparse

from myINR import *


parser = argparse.ArgumentParser(description="")
parser.add_argument("--moving",type=str,required=True)
parser.add_argument("--results",type=str,required=True)
parser.add_argument("--stack_siren",action='store_true')
parser.add_argument("--stack_z_aligned",action='store_true')
parser.add_argument("--patch_norm_mse",action='store_true')
parser.add_argument("--free",action='store_true')
args = parser.parse_args()


stack_siren = args.stack_siren



def load_img(fn,affine=None):
    img, affine_ = PW_load_img(fn,nifti_backend_name="nibabel")
    img -= img.amin()
    img /= img.amax()
    img = 2 * img - 1
    #if affine is not None:
    #    img = img.flip(dims=(1,2))
        
    affine = affine_ if affine is None else affine
    print(affine)
        
    return pch.pw_img(img[None,...],affine)



#outfn = '/disk/skibbe/DATA/ISH_nora_adult/asobi/'
#outfn = args.fd_out
moving_fn = args.moving
target_fn = '/home/username/projects_mnt/skibbe_database/template/STPT/new_ref_bl.nii'  # was /disk/skibbe/DATA/ISH_nora_adult/database/template/STPT/new_ref_bl.nii
#results_path = args.moved
output_dir = args.results

fixed_z = [93,318]

working_voxel_size = [0.2,0.2,0.2]
working_voxel_size = [0.1,0.1,0.1]

target_pw = load_img(target_fn)

target_croppred = target_pw.tensor[:,:,fixed_z[0]:fixed_z[1],:]
A_target_croppred = target_pw.affine.clone()
A_target_croppred[-1,2] += fixed_z[0] * A_target_croppred[1,1]
target_pw = pch.pw_img(target_croppred,A_target_croppred)


target_pw = tls.rescale_img(target_pw,working_voxel_size, mode = 'trilinear')
fixed_z = [0,target_pw.array_size[1]-1]


affine_ = target_pw.affine.clone()
affine_[0,0] = 0.04150755
affine_[2,2] = 0.04150755
affine_[1,1] = 0.216

moving_pw = load_img(moving_fn,affine_)
moving_z = [0,moving_pw.array_size[1]]

#new_image = nib.Nifti1Image(moving_pw.tensor[0,...].cpu().numpy(), affine=moving_pw.affine.T)

#nib.save(new_image,outfn+'moving_adjusted.nii') 

target_pw.compute_COM()
moving_pw.compute_COM()




mm = lambda x,A : torch.mm(x, A[:A.shape[-1]-1,:A.shape[-1]-1]) + A[None,-1,:A.shape[-1]-1]



A_t = target_pw.affine
A_m = moving_pw.affine

b_t = torch.zeros([2,3])
b_m = torch.zeros([2,3])
b_t[:,1] = tls.tt(fixed_z)
b_m[:,1] = tls.tt(moving_z)

b_t_w = mm(b_t,A_t)
b_m_w = mm(b_m,A_m)

s_t = b_t_w[1,1] - b_t_w[0,1]
s_m = b_m_w[1,1] - b_m_w[0,1]

scale_z = s_t/s_m
A = torch.eye(4)
A[1,1] = scale_z
A[-1,1] = b_t_w[1,1]-b_m_w[1,1]
A[-1,[0,2]] = target_pw.COM[[0,2]]-moving_pw.COM[[0,2]]


A_new = moving_pw.affine @ A

if False:
    new_image = nib.Nifti1Image(moving_pw.tensor[0,...].cpu().numpy(), affine=A_new.T)
    outfn = '/disk/skibbe/DATA/ISH_nora_adult/asobi/'
    nib.save(new_image,outfn+'moving_adjusted_scaled.nii') 




epochs=10 
block_size=[32,32,32]
steps=500 


#epochs=1
#block_size=[32,32,32]
#steps=10 

learning_rate=0.00001 
device='cuda'
omega_0=30.0
trainable_omega_0=False 
n_dims = len(block_size)
epoch_save_visualization = 1





#stack_siren = False

def re_init():
    print("reinit net")
    if stack_siren:
        
#        registration_network = StackSiren(
        registration_network = SplitStackSiren(
                                        hidden_dim=256, 
                                        hidden_n_layers=5, 
                                        last_layer_weights_small=True, 
                                        is_last_linear=True, 
                                        input_n_encoding_functions=0, 
                                        input_omega_0=omega_0, 
                                        hidden_omega_0=omega_0, 
                                        trainable_omega_0=trainable_omega_0).to(device)

    else:        
        registration_network = Siren(
                                        #input_dim=3, 
                                        #output_dim=3, 
                                        hidden_dim=256, 
                                        hidden_n_layers=5, 
                                        last_layer_weights_small=True, 
                                        is_last_linear=True, 
                                        input_n_encoding_functions=0, 
                                        input_omega_0=omega_0, 
                                        hidden_omega_0=omega_0, 
                                        trainable_omega_0=trainable_omega_0).to(device)
       
    
   
    optimizer = torch.optim.AdamW(lr=learning_rate, params=registration_network.parameters())
    
    return registration_network,optimizer

ncc = NCCLoss(is_tensor=False).to(device) # normalized cross-correlation loss function calculated over the [32,32,32] patch
lncc = LNCCLoss(is_tensor=False).to(device) # local normalized cross-correlation loss function, in this case the patch of [32,32,32] will be divided into [9,9,9] patches
lncc_2D = LNCCLoss(win=(9, 9),is_tensor=False).to(device)
jac = JacobianLossCoords(add_identity=False, is_tensor=False).to(device) # jacobian determinant based regulizer
mse = torch.nn.MSELoss()
mse_slice = torch.nn.MSELoss(reduction="none")

def lncc_s(moving,fixed):
    shape = moving.shape
    shape_tmp = [shape[0]*shape[3],shape[1],shape[2],shape[4]]
    m = moving.permute([0,3,1,2,4]).reshape(shape_tmp)
    f = fixed.permute([0,3,1,2,4]).reshape(shape_tmp)

    return lncc_2D(f,m)

def lmse_s(moving,fixed):
    shape = moving.shape
    shape_tmp = [shape[0]*shape[3],shape[1],shape[2],shape[4]]
    m = moving.permute([0,3,1,2,4]).reshape(shape_tmp)
    f = fixed.permute([0,3,1,2,4]).reshape(shape_tmp)

    f_s,f_m = torch.std_mean(f,keepdim=True,dim=(1,2,3))
    m_s,m_m = torch.std_mean(m,keepdim=True,dim=(1,2,3))
    f_n = (f-f_m)/(f_s+0.0001)
    m_n = (m-m_m)/(m_s+0.0001)
    
    return mse_slice(m_n,f_n).mean(dim=(1,2,3)).mean()


def lmse(moving,fixed):
    f_s,f_m = torch.std_mean(moving,keepdim=True)
    m_s,m_m = torch.std_mean(fixed,keepdim=True)
    f_n = (moving-f_m)/(f_s+0.0001)
    m_n = (fixed-m_m)/(m_s+0.0001)
    return mse(m_n,f_n)
    
    
#moving_image = moving.to(device, dtype=torch.float32)
#fixed_image = fixed.to(device, dtype=torch.float32)

print("INIT !")
registration_network,optimizer = re_init()



finest_patch_size_mu = (tls.tt(block_size)-1) * target_pw.img_voxel_size.cpu()
coarsest_patch_size_mu = finest_patch_size_mu
num_patches_per_scale = 10
num_scales = 1
sample_patches = lambda scale : pch.sample_patches(ref_shape = target_pw.array_size,
                    ref_affine = target_pw.affine,
                    finest_patch_size_mu = finest_patch_size_mu*scale,
                    coarsest_patch_size_mu = coarsest_patch_size_mu*scale,
                    dev = "cuda",
                    channel_setup = [
                                        # {"type":"coord","system":"torch","target_channels":[0,1,2]},
                                        {"type":"coord","system":"world","target_channels":[0,1,2]},
                                    ],
                    saliency_map = None, #{"src_id":1,"channels":[0,1,2],"weights":{"bg":1,"classes":1}},
                    coordinate_system="world", 
                    patch_size=block_size,
                    num_patches_per_scale = num_patches_per_scale,
                    num_scales = num_scales,
                    set_out_scale = -1,
                    scale_space_mode = pw_settings.default_scale_space_mode,
                    snap = "valid")

patches,patch_info = sample_patches(1)
print(patches.amax())
patches.shape





moving_pw = pch.pw_img(moving_pw.tensor.to(device),A_new.to(device))

target_pw = pch.pw_img(target_pw.tensor.to(device),target_pw.affine.to(device))


registration_network,optimizer = re_init()

#output_dir = "/disk/skibbe/DATA/ISH_nora_adult/asobi/INR/"

det_loss = lambda z,t:  torch.where(z>=t,(z-1)**2/z,(1-1/t**2)*z+2*(1-t)/t)
registration_network = registration_network.to(device)

scale_a = torch.arange(epochs)/(epochs-1)
max_scale = 8
min_scale = 1.5
scales = scale_a*min_scale + (1-scale_a)*max_scale

alpha_ncc = 1 #if not args.patch_norm_mse else 0
alpha_norm_mse = 0
if args.patch_norm_mse: 
    alpha_norm_mse = 0.5
    alpha_ncc = 0.5

if stack_siren:
    alpha_grad = 0.1
    alpha_jac = 0.1
    alpha_jac_volume = 0
    alpha_jac_area = 1
    alpha_coronal_barrier = 100
    alpha_coronal_barrier = 10000
    alpha_coronal_barrier = 0

    if args.free:
        alpha_jac = 0.0
        alpha_jac_area = 0.25
        alpha_grad = 0.05
        alpha_jac_area = 0.5
        alpha_grad = 0.5
        
else:
    alpha_grad = 0.1
    alpha_jac = 0.1
    alpha_jac_volume = 0.1
    alpha_jac_area = 0.0
    alpha_coronal_barrier = 100
    alpha_coronal_barrier = 10000
    alpha_coronal_barrier = 0

    
if args.stack_z_aligned:
    alpha_coronal_barrier = 0.01

#alpha_grad = 0
#alpha_jac = 0
#alpha_jac_volume = 0
#alpha_jac_area = 0.0
#alpha_coronal_barrier = 0


for epoch in range(epochs):
    scale = scales[epoch]
#    scale = 2
    stream = tqdm(range(steps))
    loop_monitor = MetricMonitor()
    
    for i in enumerate(stream, start=0):
        patches,patch_info = sample_patches(scale)
        image_coords = patches.permute([0,2,3,4,1]).reshape([-1,3])
        
        X = image_coords.reshape([num_patches_per_scale,np.prod(block_size), n_dims])

        X_t_torch = tls.mm_At_l2l(X,target_pw.A_world_2_torch)
        DDF_t_torch = registration_network(X_t_torch)
        DDF = torch.matmul(DDF_t_torch,torch.inverse(target_pw.A_world_2_torch[0,:3,:3]))
        
        WARP = X + DDF
        WARP_m_torch = tls.mm_At_l2l(WARP,moving_pw.A_world_2_torch)
        
        WARP_t_array = tls.mm_At_l2l(WARP,target_pw.A_world_2_array)
        DDF_t_array = torch.matmul(DDF,target_pw.A_world_2_array[0,:3,:3])

        WARP_patch = WARP_t_array 
        DDF_patch = DDF_t_array

        moved_image_pixels = pch.gather_patches(moving_pw.tensor,WARP_m_torch.reshape([num_patches_per_scale,]+block_size+[3]))
        fixed_image_pixels = pch.gather_patches(target_pw.tensor,X_t_torch.reshape([num_patches_per_scale,]+block_size+[3]))

        ################################
        
        # calculate the loss functions and update the loss tracker

        
        loss_all = torch.tensor(0)
        gl = torch.tensor(0)
        loss_ncc = torch.tensor(0)

        
        

        loss_jac = torch.tensor(0)
        loss_jac_volume = torch.tensor(0)
        loss_jac_area = torch.tensor(0)
        loss_barrier = torch.tensor(0)
        loss_mse = torch.tensor(0)

        if alpha_coronal_barrier>0:
                barrier = torch.tensor([[0,1.,0],[0,-1.,0]])[None,None,None,...].to(device)
                barrier_d = registration_network(barrier)
                #loss_barrier = barrier_d[...,1].abs().sum()
                loss_barrier = (barrier[...,1]-barrier_d[...,1]).abs().sum()
                loss_all = loss_all + alpha_coronal_barrier*loss_barrier
                
            #loss_barrier = alpha_coronal_barrier*(torch.clamp((torch.abs(WARP_m_torch[...,1])-1),min=0)**2).mean()
            #loss_all = loss_all + loss_barrier

        if alpha_ncc>0:
            if stack_siren:
                #loss_ncc =  lncc_s(moved_image_pixels, fixed_image_pixels)
                loss_ncc = (ncc(moved_image_pixels, fixed_image_pixels) 
                        + lncc_s(moved_image_pixels, fixed_image_pixels)) / 2
            else:
                loss_ncc = (ncc(moved_image_pixels, fixed_image_pixels) 
                        + lncc(moved_image_pixels, fixed_image_pixels)) / 2
                
            loss_all = loss_all + alpha_ncc*loss_ncc        

        if alpha_norm_mse > 0:
            loss_mse = (lmse(moved_image_pixels, fixed_image_pixels) 
                        + lmse_s(moved_image_pixels, fixed_image_pixels)) / 2
            loss_all = loss_all + alpha_norm_mse*loss_mse        

        if alpha_jac>0 or alpha_jac_volume>0:
            
            det = det_v(num_patches_per_scale,block_size,WARP_patch,scale)
            
            if alpha_jac>0:
                loss_jac = scale*(torch.abs(det) - det).mean()

            if alpha_jac_volume>0:
                loss_jac_volume =  (1e-5*scale/num_patches_per_scale)*det_loss(det,0.1).sum()
           
            if alpha_jac_area>0:
                det_2D = det_s(num_patches_per_scale,block_size,WARP_patch,scale)
                loss_jac_area = (1e-5*scale/num_patches_per_scale)*det_loss(det_2D,0.1).sum()
            
            loss_all = loss_all + alpha_jac*loss_jac + alpha_jac_volume*loss_jac_volume  + alpha_jac_area*loss_jac_area

        if alpha_grad>0:
            gl = grad_smooth(DDF_patch,num_patches_per_scale,block_size)
            
            loss_all = loss_all +  alpha_grad*gl

        loop_monitor.update('jac', loss_jac.item())
        loop_monitor.update('jac_v', loss_jac_volume.item())
        loop_monitor.update('jac_a', loss_jac_area.item())
        loop_monitor.update('gl', gl.item())
        loop_monitor.update('c_barrier', loss_barrier.item())
        loop_monitor.update('ncc', loss_ncc.item())
        loop_monitor.update('nmse', loss_mse.item())
       
    
        loop_monitor.update('loss', loss_all.item())
        stream.set_description('Epoch: {epoch} Scale {scale}. Train. {metric_monitor}'.format(epoch=epoch,scale=scale, metric_monitor=loop_monitor))

        optimizer.zero_grad()
        loss_all.backward()
        optimizer.step()

    
    if False:
        p = torch.cat([moved_image_pixels[-1,0,:,block_size[1]//2,:].detach().cpu()]+
                    [fixed_image_pixels[-1,0,:,block_size[1]//2,:].detach().cpu()],dim=1
                    )
        plt.imshow(p)
        plt.show()
    
    if (not (epoch+1) % epoch_save_visualization) or (epoch-1>=epochs) :

        WARP = inference(target_pw,registration_network,"cuda")
        WARP_m_torch = tls.mm_At_l2l(WARP,moving_pw.A_world_2_torch.cpu())
        temp_moved, temp_moved_g = save_results(moving_pw,target_pw,WARP_m_torch,output_dir)
        
        if epoch == 0:
            temp_moved_g_all = temp_moved_g[...,None]
        else:
            temp_moved_g_all = torch.cat([temp_moved_g_all,temp_moved_g[...,None]],dim=-1)
        new_image = nib.Nifti1Image(nimg8(temp_moved_g_all*255), affine=target_pw.affine.cpu().transpose(1,0).numpy())
        nib.save(new_image,output_dir+"moved_g_all.nii.gz") 
        

        if False:
            save_state = {'state_dict': registration_network.state_dict(),
                          'optimizer': optimizer.state_dict(),
                          'loss_all': loss_all.item()}    
            torch.save(save_state, results_path + '.pth.tar')
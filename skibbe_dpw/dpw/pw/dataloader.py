#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar  2 10:15:29 2023

@author: skibbe
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.multiprocessing as mp

import random
import matplotlib.pyplot as plt
import math
from . import tools as tls

import time

from . import patching as pch
from .settings import pw_settings

#import scipy
#import pw
from typing import Dict, Tuple, Sequence, List
import time
import copy
import os
import importlib
#import nibabel as nib

from torch.utils.data import  Dataset


global global_nifti_backend
global global_nifti_backend_name



def warp_ants_2_torch(fn_warp):
    warp, affine = PW_load_img(fn_warp,nifti_backend_name="nibabel")
    warp[...,0]*=-1
    warp[...,1]*=-1
   
    waffine = affine.to(dtype=torch.float32)
    shape = tls.tt(warp.shape[:3])
    grid = tls.create_grid(shape)*(shape[None,None,None,:]-1)
    grid_world = tls.mm_At_l2l(grid,waffine)
    grid_world_t = grid_world+warp[...,0,:]
    
    
    A_world_2_array, A_array_2_torch = pch.world_2_array(shape,waffine)
    A_w2t = tls.mm(A_world_2_array,A_array_2_torch)
    grid_torch = tls.mm_At_l2l(grid_world_t,A_w2t)
    
    grid_array = tls.mm_At_l2l(grid_world_t,A_world_2_array)
    return grid_torch,grid_array, waffine


#pw_img = tls.rescale_img(pch.pw_img(img[None,...],affine),new_img_voxel_size, mode = 'trilinear')

def PW_load_img(src,dim=3,new_img_voxel_size=None,
                mode = 'trilinear',
                nifti_backend_name="nibabel",
                channel_permute = [3,0,1,2]):
    if not os.path.isfile(src):
        print("not a file:",src)
    assert(os.path.isfile(src))
    
    global global_nifti_backend_name
    global global_nifti_backend
    
    if 'global_nifti_backend' not in globals() or global_nifti_backend_name!=nifti_backend_name:
        if nifti_backend_name == 'nibabel':
            global_nifti_backend = importlib.import_module('nibabel')
        elif nifti_backend_name == 'ants':
            print("not well tested yet. Only use for diagonal matrices")
            global_nifti_backend = importlib.import_module('ants')
        else:
            raise NotImplementedError()
        global_nifti_backend_name = nifti_backend_name
        
    if dim == 3:
        if nifti_backend_name == "nibabel":
            nib = global_nifti_backend
            data_ptr = nib.load(src)
            affine = tls.tt(data_ptr.affine.transpose())
            if data_ptr.dataobj.dtype == np.dtype([('R', 'u1'), ('G', 'u1'), ('B', 'u1')]):
                data = np.asanyarray(data_ptr.dataobj)
                data = tls.tt(np.concatenate([data["R"][None,...],data["G"][None,...],data["B"][None,...]],axis=0),dtype=torch.float32)
                
                if new_img_voxel_size is not None:
                    pw_img = tls.rescale_img(pch.pw_img(data[None,...],affine),
                                             new_img_voxel_size, mode = mode)
                    return pw_img.tensor[0,...], pw_img.affine
                return data, affine
            else:
                data = tls.tt(data_ptr.get_fdata(dtype=np.float32))#[None,...]
                if new_img_voxel_size is not None:
                    data_dims = len(data.shape)
                    if data_dims == 3:
                        data = data[None,...]
                    elif data_dims == 4:
                        data = data.permute(channel_permute)
                    else:
                        raise NotImplementedError()
                        
                    pw_img = tls.rescale_img(pch.pw_img(data,affine.to(dtype=torch.float32)),
                                             new_img_voxel_size, mode = mode)
                    
                    if data_dims == 3:
                        data = pw_img.tensor[0,...]
                    elif data_dims == 4:
                        data = pw_img.tensor.permute(tls.perm_inv(channel_permute))
                    else:
                        raise NotImplementedError()
                        
                    return data, pw_img.affine
                
                return data, affine.to(dtype=torch.float32)

                
        if nifti_backend_name == "ants":
            ants = global_nifti_backend
            img_ants = ants.image_read(src)
            affine = torch.eye(4)
            affine[:3,-1] = tls.tt(img_ants.origin) * tls.tt([-1,-1,1])
            affine[:3,:3] = torch.diag(tls.tt(img_ants.spacing))
            data = tls.tt(img_ants.numpy())
            if new_img_voxel_size is not None:
                pw_img = tls.rescale_img(pch.pw_img(data[None,...],affine.to(dtype=torch.float32)),
                                         new_img_voxel_size, mode = mode)
                return pw_img.tensor[0,...], pw_img.affine
            return data, affine.to(dtype=torch.float32)
    else:
        raise NotImplementedError()


class PWImageDataset(Dataset):
    def __init__(self, 
                    dim = 3,
                    channel_setup = [
                         {"type":"img","role":"img","src":None,"mode":"bilinear","padding_mode":"zeros","target_channels":[0],"multiscale":"max","img_loader":lambda x:None},
                         {"type":"img","role":"img","src":None,"mode":"bilinear","padding_mode":"zeros","target_channels":[1],"multiscale":"none","img_loader":lambda x:None},
                         {"type":"p2p","target_channels":[2,3,4]},
                         {"type":"valid_mask","target_channels":[5],"ref_id":0},
                    ],  
                    datasets = [['../data/marmo/STPT_template_nora.nii.gz','../data/marmo/test_pattern.nii.gz'],],
                    nifti_backend = 'nibabel'
                 ):
        super().__init__()
        self.nifti_backend_name = nifti_backend
        
        if self.nifti_backend_name == 'nibabel':
            self.nifti_backend = importlib.import_module('nibabel')
        elif self.nifti_backend_name == 'ants':
            self.nifti_backend = importlib.import_module('ants')
        else:
            raise NotImplementedError()
            
        
        self.dim = dim
        
        self.ch_setup = copy.copy(channel_setup)
        self.ch_setup_template = copy.deepcopy(self.ch_setup)
        
        
        self.datasets = datasets

        self.img_ids = []
        for ch,chid in zip(self.ch_setup,range(len(self.ch_setup))):
            if "type" in ch and ch["type"] == "img":
                self.img_ids += [chid]

        self.patches = None
        self.patch_info = None                                
        self.channel_setup_buffer = {}
        self.args = None
        self.patch_info_shared = None
        
      
            
    def resample(self,
                 **kwargs):
        
        
        
        self.args = tls.set_default(self.args, {
            "finest_patch_size_mu":None,
            "coarsest_patch_size_mu":None,
            "patch_size":None,
            "num_patches_per_scale":None,
            "total_num_patches_per_scale":None,
            "percentage_src":100,
            "num_scales":None,
            "ref_img_id":0,
            "coordinate_system":"world",
            "scale_space_mode":pw_settings.default_scale_space_mode,
            "snap":"center",
            "saliency_map":None,
            "augmentation":None,
            "channel_augmentation":None,
            "keep_imgs":False,
            "profiling":False,
            "sample_on_gpu":False,
            "patch_max_cpu":1000,
            "patch_max_gpu":50,
            "verbosity":0,
            "noise":False,
            })
        for key,value in kwargs.items():
            self.args[key] = value
        
        keep_imgs = self.args["keep_imgs"]
                   
        if not keep_imgs:
            self.channel_setup_buffer = {}
        
        
        assert(self.args["num_patches_per_scale"]==None or self.args["total_num_patches_per_scale"]==None)
        
        
        time_data_loading = 0
        time_patching = 0
        time_patch_copy = 0
        
        self.patches = None
        self.patch_info = None
        
        stride = math.ceil(len(self.datasets) * (self.args["percentage_src"]/100.0))
        
        if self.args["total_num_patches_per_scale"]:
            num_patches_per_scale = math.ceil(self.args["total_num_patches_per_scale"]/stride)
        else:
            num_patches_per_scale = self.args["num_patches_per_scale"]
        
        data_indx = torch.randperm(len(self.datasets))[:stride]
        #data_indx[stride:] = -1
        #datasets_ = self.datasets[data_indx]
        
        
        
        patch_offset = 0
        
        for D,dindx in zip(self.datasets,range(len(self.datasets))):
            if dindx in data_indx:
                ch_setup_ = copy.deepcopy(self.ch_setup)
                time_data_loading_start = time.time()
                
                if not keep_imgs or not dindx in self.channel_setup_buffer:#len(self.channel_setup_buffer)<len(D):
                    for src,chid in zip(D,self.img_ids):
                        #self.read_file(ch_setup_[chid],src)
                        ch = ch_setup_[chid]
                       # print(ch)
                        assert(ch["type"]=="img")
                        data, affine = ch["img_loader"](src)
                        ch["src"] = pch.pw_img(data, affine,ch["multiscale"],auto_init_multiscale=False)
                    if keep_imgs:
                        self.channel_setup_buffer[dindx] = ch_setup_
                
                ch_setup = self.channel_setup_buffer[dindx] if keep_imgs else ch_setup_
                
                time_data_loading += time.time() - time_data_loading_start
                    
                ref_id = self.img_ids[self.args["ref_img_id"]]
                ref_shape = ch_setup[ref_id]["src"].array_size
                ref_affine = ch_setup[ref_id]["src"].affine
                
                
    
                patch_dev = "cpu"            
                patch_max = self.args["patch_max_cpu"]
                if self.args["sample_on_gpu"]:
                    ch_setup_ = self.ch_setup_template
                    patch_dev = "cuda"
                    patch_max = self.args["patch_max_gpu"]
                    for src,chid in zip(D,self.img_ids):
                        new_obj = ch_setup[chid]["src"].cuda()
                        ch_setup_[chid]["src"]  = new_obj
                else:
                    ch_setup_ = ch_setup
                    
                    
                for src,chid in zip(D,self.img_ids):
                    ch_setup_[chid]["src"].create_multiscale_buffer()
                
                #num_patches_per_scale = self.args["num_patches_per_scale"]
                
                reps = 1
                if num_patches_per_scale>patch_max:
                    reps = math.ceil(num_patches_per_scale/patch_max)
                
                num_patches_per_scale_ = 0
                
                num_patches_per_rep = num_patches_per_scale // reps
                
                for rep in range(reps):
                    time_patching_start = time.time()
                    
                    num_patches = num_patches_per_rep
                    num_patches_per_scale_ += num_patches
                    if rep == reps-1:
                        num_patches += num_patches_per_scale - num_patches_per_scale_
                    
                    patches,patch_info = pch.sample_patches(ref_shape,
                                            ref_affine,
                                            finest_patch_size_mu = self.args["finest_patch_size_mu"],
                                            coarsest_patch_size_mu = self.args["coarsest_patch_size_mu"],
                                            dev = patch_dev,
                                            channel_setup = ch_setup_,  
                                            saliency_map = self.args["saliency_map"],
                                            patch_size=self.args["patch_size"],
                                            num_patches_per_scale = num_patches,
                                            num_scales = self.args["num_scales"],
                                            scale_space_mode = self.args["scale_space_mode"],
                                            coordinate_system = self.args["coordinate_system"],
                                            snap = self.args["snap"],
                                            noise = self.args["noise"],
                                            augmentation=self.args["augmentation"],
                                            channel_augmentation=self.args["channel_augmentation"],
                                            )
                    
                    if self.args["sample_on_gpu"]:
                        for move_key in ["A_world","A_array","A_torch","A_p2p"]:
                           # print(move_key)
                            patch_info[move_key] = patch_info[move_key].to("cpu")
                        for move_idx in range(len(patch_info["voxel_resolution"])):
                            patch_info["voxel_resolution"][move_idx] = patch_info["voxel_resolution"][move_idx].to("cpu")
                            
                        patches = patches.cpu()
                    
                    time_patching += time.time() - time_patching_start
                    
                    
                    
                    p_shape = tls.tt(patches.shape)
                    patch_info["src_ids"] = torch.ones([p_shape[0]],dtype=torch.int)*dindx
                    
                    time_patch_copy_start = time.time()
                    if self.patches is None:
                        p_shape[0] = stride*num_patches_per_scale
                        self.patches = torch.zeros(p_shape.tolist())
                    
                    #self.patches[dindx*num_patches_per_scale:(dindx+1)*num_patches_per_scale,...] = patches
                    self.patches[patch_offset:patch_offset+patches.shape[0],...] = patches
                    patch_offset = patch_offset+patches.shape[0]
        
                    if self.patch_info  is None:
                        self.patch_info = patch_info            
                    else:
                        for cat_key in ["A_world","A_array","A_torch","A_p2p","src_ids"]:
                            self.patch_info[cat_key] = torch.cat([self.patch_info[cat_key],patch_info[cat_key]],dim=0)
                        
                for src,chid in zip(D,self.img_ids):
                    ch_setup_[chid]["src"].delete_multiscale_buffer()
                time_patch_copy += time.time() - time_patch_copy_start
        
        if self.args["profiling"]:
            print("###########################################################################")
            print("time to load the images             > per dataset : {:.2f}s, total : {:.2f}s".format(time_data_loading/stride,time_data_loading))
            print("time to extract patches from images > per patch   : {:.2f}s, total : {:.2f}s, ".format(time_patching/(self.patches.shape[0]),time_patching))
            print("time to copy patch data into buffer > per batch   : {:.2f}s, total : {:.2f}s".format(time_patch_copy/stride,time_patch_copy))
            print("number of images used               >             : {} of {} images".format(len(self.datasets),data_indx.shape[0]))
            print("final batch size                    >             : {}".format(self.patches.shape[0]))
            print("###########################################################################")
           
        if self.args["sample_on_gpu"]:
            del ch_setup_
            
        self.patch_info_shared = {k: self.patch_info[k] for k in ('channel_mask', 'channel_map', 'channel_scale_mask','voxel_resolution',"channel_labels","channel_ids")}
            
            
    def __len__(self):
        if self.patches is None:
            return 0
        return self.patches.shape[0]

    def __getitem__(self, idx):
        
        return self.patches[idx,...],self.patch_info["A_world"][idx,...],self.patch_info["A_p2p"][idx,...],self.patch_info["voxel_resolution"],self.patch_info["src_ids"][idx,...],self.patch_info_shared
    
    

def PW_collate_fn(batch):
    patches = [item[0] for item in batch]
    A_world = [item[1] for item in batch]
    A_p2p = [item[2] for item in batch]
    voxel_resolution = batch[0][3]#[item[3] for item in batch]
    source_ids = [item[4] for item in batch]

    patches = torch.stack(patches, dim=0)
    A_world = torch.stack(A_world, dim=0)
    A_p2p = torch.stack(A_p2p, dim=0)
    source_ids = torch.stack(source_ids, dim=0)
    return patches, A_world, A_p2p, voxel_resolution, source_ids, batch[0][5]
  

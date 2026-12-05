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
import torch.nn.functional as F
import matplotlib.pyplot as plt
from .registration_helper import aug_moving_img
from . import registration_inference as regi


def patch_augmentation_fun_gamma(patches):
    nb = patches.shape[0]
    gamma = 0.5+torch.rand(nb,device=patches.device)
    return patches*gamma[:,None,None,None,None]

def patch_augmentation_fun_randhist(img):
        device = img.device
        nb = img.shape[0]
        hist_f = lambda x,o,s,a: ((a*((x-o)/s))**torch.tensor([0,1,2,3],device=device)[None,None,None,:]).sum(dim=3)
        hist_o = 0.5+torch.randn([nb,1,1,4],device=device)
        hist_s = 2.5*torch.rand([nb,1,1,4],device=device)+0.01
        hist_a = torch.randn([nb,1,1,4],device=device)

        shape_ = torch.tensor(img.shape)
        
        img = img.reshape([shape_[0],shape_[1],shape_[2:].prod()])
   
        hist_pre_min = img.amin(dim=-1)[...,None]
        hist_pre_max = (img.amax(dim=-1)[...,None] -hist_pre_min) + 0.00001 
        
        img -=  hist_pre_min
        img /=  hist_pre_max

        img =  hist_f(img[...,None],hist_o,hist_s,hist_a)
        
        
        hist_dmin = img.amin(dim=-1)[...,None]
        hist_dmax = (img.amax(dim=-1)[...,None]-hist_dmin) + 0.00001 
        img -=  hist_dmin
        hist_mean = img.mean(dim=-1)[...,None]+0.00000001
           
        img /=  hist_mean
           
        img = torch.clamp(img,min=0)
        
        img =  img.reshape(tuple(shape_.numpy()))
        return img    



def collect_patches_(
                    augmentation_M,
                    new_patches,
                     dev,
                    batch,
                    T_ids,
                    M_ids,
                     scale_space_method,
                     num_scales,
                     set_out_scale,
                    fixed_target_img_set=None,
                    multiscale_element_sizes=None,
                    create_target_img_list = False,
                    voxel_center_mode = None,
                    profile = False):
                #augment the moving image, extract patches from the target image

                profile_ = False
                moving_imgs = []
                target_imgs = []
                target_imgs_affine = []
                patches_ = []
                A_world_ = []
                A_p2p_ = []

                if profile:
                    pdata = {"img2gpu_f":[0,0],
                             "img2gpu_m1":[0,0],
                             "img2gpu_m2":[0,0],
                             "img2gpu":[0,0],
                             "gather":[0,0],
                             "clone":[0,0],
                            }
                        
                for indx,(t_id,m_id) in enumerate(zip(T_ids,M_ids)):
                    if profile:
                        start = time.time()
                        start_ = time.time()
                    
                    if fixed_target_img_set is not None:
                        #tem_id = torch.randperm(len(fixed_target_img_set)).tolist()
                        #img_T = pch.pw_img(fixed_target_img_set[t_id[0]].tensor.to(device=dev),
                        #                   fixed_target_img_set[t_id[0]].affine.to(dev),scale_space_method)
                        img_T = pch.pw_img(fixed_target_img_set[t_id].tensor.to(device=dev),
                                           fixed_target_img_set[t_id].affine.to(dev),scale_space_method,profile=profile_,
                                           voxel_center_mode=voxel_center_mode)
                    else:
                        img_T = pch.pw_img(batch[t_id].tensor.to(device=dev),batch[t_id].affine.to(dev),
                                           multiscale=scale_space_method,
                                           multiscale_element_sizes=multiscale_element_sizes,profile=profile,voxel_center_mode=voxel_center_mode)

                    if profile:
                        pdata["img2gpu_f"][0] += time.time() -  start
                        pdata["img2gpu_f"][1] += 1
                        start = time.time()
                    img_M = pch.pw_img(batch[m_id].tensor.to(device=dev),batch[m_id].affine.to(dev),"none",profile=profile_)

                    if profile:
                        pdata["img2gpu_m1"][0] += time.time() -  start
                        pdata["img2gpu_m1"][1] += 1
                        start = time.time()
                        
                    affine_M_ = aug_moving_img(img_M,augmentation_M)
    
                    img_M_ = pch.pw_img(img_M.tensor, affine_M_,
                                        multiscale=scale_space_method,
                                        multiscale_element_sizes=multiscale_element_sizes,profile=profile_,voxel_center_mode=voxel_center_mode)

                    if profile:
                        pdata["img2gpu_m2"][0] += time.time() -  start
                        pdata["img2gpu_m2"][1] += 1
                        start = time.time()
                    # I want to keep the original resolution as hint for selecting the appropriate image from the pyramid
                    img_M_.img_voxel_size_for_multiscale = img_M.img_voxel_size_for_multiscale.clone()
                    
    
                    moving_imgs += [img_M_]
                    if create_target_img_list:
                        target_imgs += [img_T]
                        
                    target_imgs_affine += [img_T.affine]

                    if profile:
                        pdata["img2gpu"][0] += time.time() -  start_
                        pdata["img2gpu"][1] += 1
                        start = time.time()

                    
                    patches__,patch_info = new_patches(img_T,
                                                       num_scales=num_scales,
                                                       set_out_scale=set_out_scale)
                    if profile:
                        pdata["gather"][0] += time.time() -  start
                        pdata["gather"][1] += 1
                        start = time.time()

                    
                    patches_ += [patches__.clone()]
                    A_world_ += [ patch_info["A_world"].clone()]
                    A_p2p_ += [ patch_info["A_p2p"].clone()]

                    if profile:
                        pdata["clone"][0] += time.time() -  start
                        pdata["clone"][1] += 1
                        start = time.time()

                if profile:
                    for key in pdata:
                        if pdata[key][0] > 0.0001:
                            print(key,"   ",pdata[key][0]/pdata[key][1],"   avg over ",pdata[key][1])

                if create_target_img_list:
                    return moving_imgs,target_imgs_affine,patches_,A_world_,A_p2p_,patch_info,target_imgs
                return moving_imgs,target_imgs_affine,patches_,A_world_,A_p2p_,patch_info


def collect_training_patches(
                augmentation_M,
                new_patches,
                dev,
                 batch,
                 scale_space_method,
                 num_scales,
                 set_out_scale,
                 unsupervised=True,
                 self_supervised=False,
                 fixed_target_img_set=None,
                 multiscale_element_sizes=None,
                 voxel_center_mode = None,
                 augmentation_M_super = None,
                create_target_img_list = False,
                profile = False,
                ):

    
            if augmentation_M_super is None:
                augmentation_M_super = augmentation_M
                
            moving_imgs = []
            target_imgs = []
            tar_imgs = []
            target_imgs_affine = []
            patches_ = []
            A_world_ = []
            A_p2p_ = []
            train_supervised = []

            
            collect_fun = lambda T_ids,M_ids,augmentation_M,fixed_target_img_set: collect_patches_(
                        augmentation_M=augmentation_M,
                        new_patches=new_patches,
                         dev=dev,
                         batch=batch,                    
                           T_ids=T_ids,
                           M_ids=M_ids,
                           scale_space_method=scale_space_method,
                           set_out_scale=set_out_scale,
                           num_scales=num_scales,
                            fixed_target_img_set=fixed_target_img_set,
                            multiscale_element_sizes=multiscale_element_sizes,
                            voxel_center_mode=voxel_center_mode,
                            create_target_img_list=create_target_img_list,
                            profile=profile)
                    
            if unsupervised:

                if fixed_target_img_set is not None:
                    T_ids = torch.randint(0, len(fixed_target_img_set), [len(batch)]).tolist()
                    M_ids = list(range(len(batch)))
                else:
                    perm = torch.randperm(len(batch))
                    T_ids = perm[:math.ceil(len(perm)/2)].tolist()
                    M_ids = perm[math.floor(len(perm)/2):].tolist()

                if create_target_img_list:
                    m_i,t,p,A_w,A_p,patch_info,t_i = collect_fun(augmentation_M=augmentation_M,
                                                                T_ids=T_ids,
                                                                M_ids=M_ids,
                                                                fixed_target_img_set=fixed_target_img_set)
                else:
                    m_i,t,p,A_w,A_p,patch_info = collect_fun(augmentation_M=augmentation_M,
                                                                T_ids=T_ids,
                                                                M_ids=M_ids,
                                                                fixed_target_img_set=fixed_target_img_set)
                
                #m,t,p,A_w,A_p,patch_info = collect_patches_(
                #        augmentation_M=augmentation_M,
                #        new_patches=new_patches,
                #         dev=dev,
                #         batch=batch,                    
                #           T_ids=T_ids,
                #           M_ids=M_ids,
                #           scale_space_method=scale_space_method,
                #           set_out_scale=set_out_scale,
                #           num_scales=num_scales,
                #            fixed_target_img_set=fixed_target_img_set,
                #            multiscale_element_sizes=multiscale_element_sizes)
                moving_imgs += m_i
                if create_target_img_list:
                    target_imgs += t_i
                    
                target_imgs_affine += t
                patches_ += p
                A_world_ += A_w
                A_p2p_ += A_p

                train_supervised += [False,]*len(T_ids)*p[0].shape[0]

            if self_supervised:
                T_ids = list(range(len(batch)))

                if create_target_img_list:
                    m_i,t,p,A_w,A_p,patch_info,t_i = collect_fun(augmentation_M=augmentation_M_super,
                                                                T_ids=T_ids,
                                                                M_ids=T_ids,
                                                                fixed_target_img_set=None)
                else:
                    m_i,t,p,A_w,A_p,patch_info = collect_fun(augmentation_M=augmentation_M_super,
                                                                T_ids=T_ids,
                                                                M_ids=T_ids,
                                                                fixed_target_img_set=None)
                #m,t,p,A_w,A_p,patch_info = collect_patches_(
                #         augmentation_M=augmentation_M_super,
                #         new_patches=new_patches,
                #          dev=dev,
                #          batch=batch,                    
                #        T_ids=T_ids,
                #        M_ids=T_ids,
                #        scale_space_method=scale_space_method,
                #        set_out_scale=set_out_scale,
                #        num_scales=num_scales,
                #        fixed_target_img_set=None,
                #        multiscale_element_sizes=multiscale_element_sizes)
                moving_imgs += m_i

                if create_target_img_list:
                    target_imgs += t_i
                    
                target_imgs_affine += t
                patches_ += p
                A_world_ += A_w
                A_p2p_ += A_p

                train_supervised += [True,]*len(T_ids)*p[0].shape[0]
                    
            patches_x = torch.cat(patches_,dim=0)
            A_world = torch.cat(A_world_,dim=0)
            A_p2p = torch.cat(A_p2p_,dim=0)

     
                
            if create_target_img_list:
                    return patches_x, A_world, A_p2p, target_imgs_affine, tls.tt(train_supervised), patch_info, moving_imgs, target_imgs, (M_ids,T_ids)
               
            return patches_x, A_world, A_p2p, target_imgs_affine, tls.tt(train_supervised), patch_info, moving_imgs


def smoothness_loss(delta,voxel_resolution):
        grad_x = tls.im_grad(delta[:,None,0,...])/voxel_resolution[0]
        grad_y = tls.im_grad(delta[:,None,1,...])/voxel_resolution[1]
        grad_z = tls.im_grad(delta[:,None,2,...])/voxel_resolution[2]
        return  (grad_x**2+grad_y**2+grad_z**2).mean()

def jacobian_loss(coordinates_M,
                  voxel_resolution,mode="log",
                  eps = 0.0001,
                  neg_gauss={
                      "n":2,
                      "w":1,
                      "s":0.25,
                      "t":0.2
                      },
                  RELU={
                      "w":100,
                      "t":0.2
                      }):
        
    
    warp_grad_x = tls.im_grad(coordinates_M[:,None,0,...])/voxel_resolution[0]
    warp_grad_y = tls.im_grad(coordinates_M[:,None,1,...])/voxel_resolution[1]
    warp_grad_z = tls.im_grad(coordinates_M[:,None,2,...])/voxel_resolution[2]
    jac = torch.cat([warp_grad_x.permute([0,2,3,4,1])[...,None],
                     warp_grad_y.permute([0,2,3,4,1])[...,None],
                     warp_grad_z.permute([0,2,3,4,1])[...,None],
                    ],dim=5)

    det = torch.det(jac)

    if mode == "det":
        return det
    
    if mode=="log":
        return torch.abs(torch.log(torch.abs(det)+eps)).mean()
    
    elif mode=="log_neg_2":
        log_loss = torch.abs(torch.log(torch.abs(det)+eps)).mean()
        t = 0.25
        g = 2
        
        t = 0.2
        g = 1
        neg_loss_mask = (det<t)
        if neg_loss_mask.sum()>0:
            #neg_loss =  (torch.exp(-2*(det[neg_loss_mask]-0.25))-1).mean()
            #neg_loss =  (torch.exp(-2*(det[neg_loss_mask]-0.25))-1).amax()
            #neg_loss =  (torch.exp(-(det[neg_loss_mask]-0.1))-1).amax()
            neg_loss =  (torch.exp(-g*(det[neg_loss_mask]-t))-1).amax()
            return log_loss + neg_loss
        else:
            return log_loss
        
    elif mode=="log_neg_3":
        log_loss = torch.abs(torch.log(torch.abs(det)+eps)).mean()
        t = 0.25
        g = 2
        
        t = 0.2
        n = 2
        w = 1
        s = 2
        neg_loss_mask = (det<t)
        if neg_loss_mask.sum()>0:
            neg_loss =  w*(1-torch.exp(-((det[neg_loss_mask]-t)/s)**n)).amax()
            return log_loss + neg_loss
        else:
            return log_loss
        
    elif mode=="log_neg_2_mean":
        log_loss = torch.abs(torch.log(torch.abs(det)+eps)).mean()
        t = 0.25
        g = 2
        
        t = 0.2
        g = 1
        neg_loss_mask = (det<t)
        if neg_loss_mask.sum()>0:
            #neg_loss =  (torch.exp(-2*(det[neg_loss_mask]-0.25))-1).mean()
            #neg_loss =  (torch.exp(-2*(det[neg_loss_mask]-0.25))-1).amax()
            #neg_loss =  (torch.exp(-(det[neg_loss_mask]-0.1))-1).amax()
            neg_loss =  (torch.exp(-g*(det[neg_loss_mask]-t))-1).mean()
            return log_loss + neg_loss
        else:
            return log_loss
        
    elif mode=="neg_gauss":
        log_loss = 0
        n = neg_gauss["n"]
        w = neg_gauss["w"]
        s = neg_gauss["s"]
        t = neg_gauss["t"]
        
        
        neg_det_loss = lambda x,t,w,s,n: w*(1-torch.exp(-((det-t)/s)**n))
        
        l_batch = neg_det_loss(det,t,w,s,n).amax(dim=(1,2,3))
        return l_batch.mean()
        #neg_loss_mask = (det<t)
        #if neg_loss_mask.sum()>0:
        #    neg_loss =  w*(1-torch.exp(-((det[neg_loss_mask]-t)/s)**n)).amax()
            
        #return log_loss 
    
    elif mode=="RELU":
        log_loss = 0
        w = neg_gauss["w"]
        t = neg_gauss["t"]
        neg_det_loss = lambda x,t,w: torch.nn.functional.relu(-w*(x-t))
        
   
        l_batch = neg_det_loss(det,t,w).amax(dim=(1,2,3))
      
        return l_batch.mean()
        #neg_loss_mask = (det<t)
        #if neg_loss_mask.sum()>0:
        #    neg_loss =  np(det[neg_loss_mask],t,w).amax()
            
        #return log_loss 
 #       t = 0.2
 #       w = 100
        

    
    elif mode=="log_neg":
        log_loss = torch.abs(torch.log(torch.abs(det)+eps)).mean()
        neg_loss_mask = (det<0)
        #neg_loss =  (neg_loss_mask * (det**2)).sum() * (1./neg_loss_mask.sum())
        neg_loss =  (neg_loss_mask*1.).mean()
        #neg_loss =  ((det[neg_loss_mask]**2)).mean()
       # print("uhhh")
        return  log_loss + 100*neg_loss
    
    elif mode=="log_2":
        return ((torch.log(torch.abs(det)+eps))**2).mean()
    elif mode=="abs":
        return (torch.abs(1-det).mean())
    else:
        raise NotImplementedError()


def gather_moved_patches(moving_imgs,
                          coordinates_T,
                          coordinates_M,
                          train_supervised,
                          voxel_resolution,
                          interpolation,
                          target_imgs_affine=None,
                          add_label=False,
                          add_moving_valid_mask=False):

    num_imgs = len(moving_imgs)
    batch_size = coordinates_T.shape[0]
    batch_stride = batch_size // num_imgs
    assert(batch_stride*num_imgs == batch_size)
    
    coordinates_M_gt_ = []
    patches_M = []
    patches_M_mask = None
    
    for indx, pw_img_M in enumerate(moving_imgs):
        batch_start = indx * batch_stride
        batch_end = batch_start + batch_stride
        grid_torch = tls.mm_At_c2l(coordinates_M[batch_start:batch_end,...],pw_img_M.A_world_2_torch)
        
        if add_label:
            #print(pw_img_M.tensor.shape)
            patch_M_I = pch.gather_patches(pw_img_M.get_array(voxel_resolution)[:1,...],
                               grid_torch,
                               padding_mode="zeros",
                               mode=interpolation)
            patch_M_L = pch.gather_patches(pw_img_M.tensor[1:,...],
                               grid_torch,
                               padding_mode="zeros",
                               mode="nearest")
            patch_M_ = torch.cat([patch_M_I,patch_M_L],dim=1)
        else:
            patch_M_ = pch.gather_patches(pw_img_M.get_array(voxel_resolution),
                               grid_torch,
                               padding_mode="zeros",
                               mode=interpolation)
        
        if add_moving_valid_mask:
            valid_mask = torch.ones_like(pw_img_M.get_array(voxel_resolution)[:1,...])
            patch_M_V = pch.gather_patches(valid_mask,
                               grid_torch.detach(),
                               padding_mode="zeros",
                               mode="nearest")
          #  print("patch_M_V.requires_grad :",patch_M_V.requires_grad)
           # print("valid_mask.requires_grad :",valid_mask.requires_grad)
            
            del valid_mask
            #patch_M_ = torch.cat([patch_M_,patch_M_V],dim=1)
            if patches_M_mask is None:
                patches_M_mask = []
            patches_M_mask += [patch_M_V.clone()]
        
        patches_M += [patch_M_.clone()]

        sv = train_supervised[batch_start:batch_end]

        if sv.any():
            assert(sv.all())
            T2M = tls.mm(torch.inverse(pw_img_M.affine),target_imgs_affine[indx])
            coordinates_M_gt_ += [tls.mm_At_c2c(coordinates_T[batch_start:batch_end,...],T2M[None,...])]
            

    patch_M = torch.cat(patches_M,dim=0)
    
    if add_moving_valid_mask:
        patches_M_mask = torch.cat(patches_M_mask,dim=0)

    if len(coordinates_M_gt_) > 0:
        coordinates_M_gt = torch.cat(coordinates_M_gt_,dim=0)
        return patch_M, coordinates_M_gt,patches_M_mask
    
    return patch_M, None,patches_M_mask


def gather_patches_for_loss(
                 patch_info,
                 moving_imgs,
                 train_supervised,
                 patches_x,
                 delta,
                 scale,
                 interpolation,
                 target_imgs_affine,
                 add_label = False,
                 select_masks = {"moving":False,"target":True}):
    ch_ids = patch_info["channel_ids"]
    voxel_resolution = patch_info["voxel_resolution"]
    input_channel_map = [patch_info["channel_map"][a] for a in range(len(patch_info["channel_map"]))]
    #print(input_channel_map )
    
    find_key = lambda x: [k for k,l in patch_info["channel_labels"].items() if l==x][0]
    img_mask = patch_info["channel_mask"][find_key(pch.R_ID.ID_IMG)]
    coordinate_mask = patch_info["channel_mask"][find_key(pch.R_ID.ID_COORD)]
    
    scale_mask = patch_info["channel_scale_mask"]
    valid_mask = patch_info["channel_mask"][find_key(pch.R_ID.ID_VALID_MASK)]
    
    #img_mask = torch.tensor(np.where(np.array(input_channel_map) == "img")[0])
    #coordinate_mask = torch.tensor(np.where(np.array(input_channel_map) == "coord")[0])
    #valid_mask = torch.tensor(np.where(np.array(input_channel_map) == "valid_mask")[0])
    

    cmask = torch.logical_and(coordinate_mask, scale_mask==scale)
    coordinates_T = patches_x[:,cmask,...]

    vmask = torch.logical_and(valid_mask, scale_mask==scale)
    


    if add_label:
        label_mask = patch_info["channel_mask"][find_key(pch.R_ID.ID_LABEL)]
        img_mask = torch.logical_or(img_mask, label_mask)
        imask = torch.logical_and(img_mask, scale_mask==scale)
        patch_T =  patches_x[:,imask,...]   
    else:
        imask = torch.logical_and(img_mask, scale_mask==scale)
        patch_T =  patches_x[:,imask,...]   


    coordinates_M = coordinates_T + delta

    patch_M, coordinates_M_gt,patch_M_mask = gather_moved_patches(moving_imgs,
                          coordinates_T,
                          coordinates_M,
                          train_supervised,
                          voxel_resolution[scale],
                          interpolation,
                          target_imgs_affine,
                          add_label,
                          add_moving_valid_mask=select_masks["moving"])

    patch_Mask = None
    if select_masks["target"]:
        patch_Mask = patches_x[:,vmask,...]
    if select_masks["moving"]:
        if patch_Mask is None:
            patch_Mask = patch_M_mask
        else:
            #patch_Mask = torch.minimum(patch_Mask , patch_M_mask)
            patch_Mask = patch_Mask + patch_M_mask
    
    #if add_moving_valid_mask:
     #   print("merge masks")
    #    patch_Mask = torch.minimum(patches_x[:,vmask,...] , patch_M_mask)
    #else:
    #    patch_Mask =  patches_x[:,vmask,...]   
    
    return coordinates_T,patch_T,patch_Mask,coordinates_M,coordinates_M_gt,patch_M
                    
def gather_patches(
                 patch_info,
                 imgs,
                 train_supervised,
                 patches_x,
                 delta,
                 scale,
                 interpolation,
                 target_imgs_affine,
                 add_label = False,
                 img_is_moving_img = False):
    ch_ids = patch_info["channel_ids"]
    voxel_resolution = patch_info["voxel_resolution"]
    input_channel_map = [patch_info["channel_map"][a] for a in range(len(patch_info["channel_map"]))]
    
    find_key = lambda x: [k for k,l in patch_info["channel_labels"].items() if l==x][0]
    img_mask = patch_info["channel_mask"][find_key(pch.R_ID.ID_IMG)]
    coordinate_mask = patch_info["channel_mask"][find_key(pch.R_ID.ID_COORD)]
    
    scale_mask = patch_info["channel_scale_mask"]
    valid_mask = patch_info["channel_mask"][find_key(pch.R_ID.ID_VALID_MASK)]
    
    cmask = torch.logical_and(coordinate_mask, scale_mask==scale)
    coordinates_T = patches_x[:,cmask,...]


    if img_is_moving_img:
        coordinates_M = coordinates_T + delta
    else:
        coordinates_M = coordinates_T 
        
    patch_M, coordinates_M_gt,_ = gather_moved_patches(imgs,
                          coordinates_T,
                          coordinates_M,
                          train_supervised,
                          voxel_resolution[scale],
                          interpolation,
                          target_imgs_affine,
                          add_label)

    return patch_M
                     

def compute_losses(
                 patch_T,
                 patch_M,
                 patch_Mask,
                 coordinates_M,
                 coordinates_T,
                 coordinates_M_gt,
                 delta,
                 scale,
                 voxel_resolution,
                 patch_losses,
                 alpha_g,
                 alpha_det,
                 supervised_losses=None,
                 train_supervised=None,
                 prior_fun=None,
                 det_mode = "log"):

    dev = delta.device
    #error = torch.tensor(0.0,device=dev)
    
    error_g = torch.tensor(0.0,device=dev)
    error_det = torch.tensor(0.0,device=dev)
    error_patch = torch.tensor(0.0,device=dev)
    error_coordinates = torch.tensor(0.0,device=dev)


    if alpha_g > 0:
        error_g = alpha_g * smoothness_loss(delta,
                              voxel_resolution[scale])
    
    if alpha_det > 0:
        if type(det_mode) == str:
            error_det = alpha_det * jacobian_loss(coordinates_M,
                                voxel_resolution[scale],
                                mode=det_mode)
        else:
            #normalized_spacing = coordinates_M/voxel_resolution[scale][None,:,None,None,None]
            #neg_panelty = jacobian_loss(coordinates_M,
            #                    voxel_resolution[scale],
            #                    mode="neg_gauss")
           # 
           # error_det = alpha_det * (neg_panelty+det_mode(normalized_spacing))
           error_det = alpha_det * det_mode(coordinates_M,
                                            voxel_resolution[scale])
           
        
        #mloss = monai.losses.BendingEnergyLoss(normalize=False, reduction=LossReduction.MEAN)
        

    if prior_fun is not None:
        assert(alpha_g<=0 and alpha_det<=0)
        error_g = prior_fun(coordinates_M,delta,voxel_resolution[scale],scale)


    
    
    pred_patch = patch_M*patch_Mask
    target_patch = patch_T*patch_Mask
    
    for lindx,(w,gloss,has_scale_param) in enumerate(patch_losses):
        if w>0:
            error_patch += w*(gloss(pred_patch,target_patch,scale) if has_scale_param else gloss(pred_patch,target_patch))
    
    if coordinates_M_gt is not None:
                delta_gt = coordinates_M_gt - coordinates_T[train_supervised,...]

                delta_ = delta[train_supervised,...] / voxel_resolution[0][None,:,None,None,None]
                delta_gt_ = delta_gt / voxel_resolution[0][None,:,None,None,None]
        
                patch_Mask_ = patch_Mask[train_supervised,...]

                for lindx,(w,gloss) in enumerate(supervised_losses):    
                    error_coordinates += w*gloss(delta_*patch_Mask_,-delta_gt_*patch_Mask_)

    return error_patch, error_coordinates, error_det, error_g

             

def compute_losses_new(
                 patch_T,
                 patch_M,
                 patch_Mask,
                 coordinates_M,
                 coordinates_T,
                 coordinates_M_gt,
                 delta,
                 scale,
                 voxel_resolution,
                 patch_losses,
                 supervised_losses=None,
                 train_supervised=None,
                 prior_fun=None,
                # det_mode = "log"
		):

    dev = delta.device
    
    error_g = torch.tensor(0.0,device=dev)
    error_det = torch.tensor(0.0,device=dev)
    error_patch = torch.tensor(0.0,device=dev)
    error_coordinates = torch.tensor(0.0,device=dev)

    if prior_fun is not None:
        error_g = prior_fun(coordinates_M,delta,voxel_resolution[scale],scale)
    
    
    pred_patch = patch_M #if patch_Mask is None else  patch_M*patch_Mask
    target_patch = patch_T #if patch_Mask is None else patch_T*patch_Mask

    for lindx,(w,gloss) in enumerate(patch_losses):
        if w>0:
            error_patch += w * gloss(pred_patch,target_patch,scale,patch_Mask)
            
    if coordinates_M_gt is not None:
               assert(False)

    return error_patch, error_coordinates, error_det, error_g


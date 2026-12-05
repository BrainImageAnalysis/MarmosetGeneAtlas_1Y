# -*- coding: utf-8 -*-

from monai.losses import GlobalMutualInformationLoss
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
from . import augment as aug
import matplotlib.pyplot as plt






def estimate_training_resolutions_new(dataset_train,
                                  patch_size,
                                  dev,
                                  best_res_scale=1,
                                  selection="max",
                                  isotropic = True):
    
    best_res = []
    best_shape_mu = []
    
    for indx,d_ in enumerate(dataset_train.data):
        d = d_[0] if type(d_)  == list else d_
        ref_array_size, ref_array_size_mu, ref_voxel_size, ref_affine = tls.get_ref_system(d.array_size,d.affine)
    
        best_res += [ref_voxel_size[None,...]]
        best_shape_mu += [ref_array_size_mu[None,...]]

    
    best_res_max = torch.amin(torch.cat(best_res,dim=0),dim=0)
    best_shape_mu_max = torch.amax(torch.cat(best_shape_mu,dim=0),dim=0)
    
    best_res_min = torch.amax(torch.cat(best_res,dim=0),dim=0)
    best_shape_mu_min = torch.amin(torch.cat(best_shape_mu,dim=0),dim=0)
    
    best_res_med = torch.median(torch.cat(best_res,dim=0),dim=0)
    best_shape_mu_med = torch.median(torch.cat(best_shape_mu,dim=0),dim=0)
    
    
    if selection == "max":
        best_res = best_res_max
        best_shape_mu = best_shape_mu_max
    elif selection == "min":
        best_res = best_res_min
        best_shape_mu = best_shape_mu_min
    elif selection == "med":
        best_res = best_res_med
        best_shape_mu = best_shape_mu_med
    
    min_res = best_res_min
    
    
    if isotropic:
        best_res = torch.clamp(best_res,max=best_res.amin())
        min_res = torch.clamp(min_res,min=min_res.amax())
        
        
    
        
    best_shape_mu = best_shape_mu.to(device=dev)
    best_res = (best_res*best_res_scale).to(device=dev)
    
    finest_patch_size_mu =  best_res * (tls.tt(patch_size,device=dev)-1)
    coarsest_patch_size_mu = torch.clamp(best_shape_mu,min=best_shape_mu.amax()).to(device=dev)
    
    return best_shape_mu, best_res,min_res,finest_patch_size_mu,coarsest_patch_size_mu

def estimate_training_resolutions(dataset_train,
                                  patch_size,
                                  dev,best_res_scale=1):
    for indx,d in enumerate(dataset_train.data):
        ref_array_size, ref_array_size_mu, ref_voxel_size, ref_affine = tls.get_ref_system(d.array_size,d.affine)
    
        if indx == 0:
            best_res = ref_voxel_size
            #best_shape = ref_array_size
            best_shape_mu = ref_array_size_mu
    
        if torch.all(ref_voxel_size<best_res):
            best_res = ref_voxel_size
            #best_affine = ref_affine
        if torch.all(ref_array_size_mu>best_shape_mu):
            best_shape_mu = ref_array_size_mu

    best_shape_mu = best_shape_mu.to(device=dev)
    best_res = (best_res*best_res_scale).to(device=dev)
    
    finest_patch_size_mu =  best_res * (tls.tt(patch_size,device=dev)-1)
    coarsest_patch_size_mu = torch.clamp(best_shape_mu,min=best_shape_mu.amax()).to(device=dev)
    
    return best_shape_mu, best_res,finest_patch_size_mu,coarsest_patch_size_mu



class preview_img():
    def __init__(self):
        self.clear()
        
    def clear(self):
        self.bindx = None
        self.iindx = None
        self.preview_batch_start = None
        self.preview_batch_end = None
        self.Preview = None
        self.is_super = False
        
    def update(self,
               patch_size,
              moving_imgs,
              coordinates_T,
              voxel_resolution,
              scale,
              patch_T,
              patch_M,
              interpolation,
              train_supervised,
              m_fun = None,
              t_fun = None,
              dim=-1,
              bindx=None,
              iindx=None):
        
        num_imgs = len(moving_imgs)
        batch_size = coordinates_T.shape[0]
        batch_stride = batch_size // num_imgs
                              
        if self.Preview is None:
            
            self.iindx = torch.randint(len(moving_imgs),[1]).item() if iindx is None else iindx
            self.preview_batch_start = self.iindx * batch_stride
            self.preview_batch_end = self.preview_batch_start + batch_stride
            self.is_super = train_supervised[self.iindx*batch_stride]
            
        pw_img_M_example = moving_imgs[self.iindx]
            
       #     moving_affine_ = pw_img_M_example.affine
            #target_affine_ = target_imgs_affine[iindx]

        grid_torch = tls.mm_At_c2l(coordinates_T[self.preview_batch_start:self.preview_batch_end,...],pw_img_M_example.A_world_2_torch)

        patch_M_org = pch.gather_patches(pw_img_M_example.get_array(voxel_resolution[scale]),
                           grid_torch,
                           padding_mode="zeros",
                           mode=interpolation)

        patch_T_ = patch_T[self.preview_batch_start:self.preview_batch_end,...]
        patch_M_ = patch_M[self.preview_batch_start:self.preview_batch_end,...]

        if self.Preview is  None:#scale == 0:
            #init_preview = False
            if bindx is None:
                self.bindx = torch.randint(patch_T_.shape[0],[1]).item()
            else:
                self.bindx = bindx

        

        pdiff0 = patch_M_[self.bindx,0,...]-patch_T_[self.bindx,0,...]
        pdiff1 = patch_M_[self.bindx,0,...]-patch_M_org[self.bindx,0,...]
        preview = torch.cat([pdiff0,patch_T_[self.bindx,0,...],patch_M_[self.bindx,0,...],patch_M_org[self.bindx,0,...],pdiff1],dim=1).detach().cpu()
        
        if dim == -1:
            self.Preview = preview[...,patch_size[-1]//2] if self.Preview is None else torch.cat([self.Preview,preview[...,patch_size[-1]//2]],dim=0)
        elif dim == 0:
            self.Preview = preview[patch_size[0]//2,...] if self.Preview is None else torch.cat([self.Preview,preview[patch_size[0]//2,...]],dim=0)
        elif dim == 1:
            self.Preview = preview[:,patch_size[1]//2,...] if self.Preview is None else torch.cat([self.Preview,preview[:,patch_size[1]//2,...]],dim=0)

    def show(self):
        plt.imshow(self.Preview)
        plt.title("img indx:"+str(self.iindx)+" batch_indx:"+str(self.bindx)+" "+("(self supervised)" if self.is_super else "(unsupervised)")  )
        plt.axis('off')
        plt.show()
        
        

class error_hist():
    def __init__(self,max_hist=1000):
        self.error_hist = {}
        self.max_hist = max_hist
    
    
    def add(self,keyword):
        self.error_hist[keyword] = [[],[]]
    
    def update(self,keyword,value):
        self.error_hist[keyword][0] += [value] 
        
        if len(self.error_hist[keyword][1])>0:
            alpha = 0.9
            sv = self.error_hist[keyword][1][-1]*alpha + value*(1-alpha)
            self.error_hist[keyword][1] += [sv]
        else:
            self.error_hist[keyword][1] += [value]
            
            
    
    def plot(self):
        num_plots = 0
        for key in self.error_hist:
            num_plots += len(self.error_hist[key])>0
        
        fig, axs = plt.subplots(num_plots)
        
        if type(axs)!=np.ndarray:
            axs = np.array([axs])
        
        num_plots = 0
        for ind,key in enumerate(self.error_hist):
            if len(self.error_hist[key][0])>0:
                while len(self.error_hist[key][0])>self.max_hist:
                        self.error_hist[key][0].pop(0)
                        self.error_hist[key][1].pop(0)
                    
              #  data = tls.tt(self.error_hist[key][0])
                #y_lim_min = data[-len(data//2):].amin()+0.0001
               # y_lim_max = data[-len(data//2):].amax()-0.0001
                #y_lim_max += (y_lim_max-y_lim_min)/2#+0.000001
                
                axs[num_plots].set_title(key)
                axs[num_plots].plot(self.error_hist[key][0])
                axs[num_plots].plot(self.error_hist[key][1])
                #axs[num_plots].set_ylim([y_lim_min, y_lim_max])
                
                #axs[num_plots].xticks([],"")
                num_plots += 1
        
        for ax in axs:
            ax.set_xticks([])
        
        fig.tight_layout()
        plt.show()


def plot_delta(delta):
    sc_imgs = []
    num_labels = delta.shape[1]
    for cind in range(num_labels):
        sc_imgs += [delta[0,cind,...,delta.shape[-1]//2].cpu()]


    plt.imshow(torch.cat(sc_imgs,dim=1))
    plt.axis("off")
   # plt.colorbar()
    plt.show()


def plot_result_simple(
                delta,img_M,
                img_T,
                ref_affine,
                ref_shape,
                update_mem=None,
                skip=[]):
    w2t_M = img_M.A_world_2_torch
    w2a_M = img_M.A_world_2_array
    
    if update_mem is not None:
        update_mem("plot_result init")

    dev = img_T.affine.device
    ref_shape_ = ref_shape.to(device=dev)
    ref_affine_ = ref_affine.to(device=dev)
    
    if tls.PW_NEW_ARRAY_MAP:
        grid = tls.create_grid(ref_shape_,device=dev)*(ref_shape_[None,None,None,:]-1)
    else:
        grid = tls.create_grid(ref_shape_,device=dev)*(ref_shape_[None,None,None,:])
    coordinates_T = tls.mm_At_l2c(grid[None,...],ref_affine_[None,...])
    

    if update_mem is not None:
        update_mem("after computing coordinates_T")
    
    coordinates_M = coordinates_T + torch.nn.functional.interpolate(delta, size=coordinates_T.shape[2:], mode='trilinear', align_corners=True)
    

    if update_mem is not None:
        update_mem("after computing coordinates_M")

    if tls.PW_NEW_ARRAY_MAP:
        grid_ = tls.create_grid(img_M.array_size,device=dev)*(img_M.array_size[None,None,None,:]-1)
    else:
        grid_ = tls.create_grid(img_M.array_size,device=dev)*img_M.array_size[None,None,None,:]

    if update_mem is not None:
        update_mem("after computing crid image")
    
    grid_torch_moved = tls.mm_At_c2l(coordinates_M,w2t_M)
    
    if not "grid_array_moved" in skip:
        grid_array_moved = tls.mm_At_c2l(coordinates_M,w2a_M)
    else:
        grid_array_moved = None
    
    patch_M = pch.gather_patches(img_M.tensor,                             
                       grid_torch_moved,
                       padding_mode="zeros",
                       mode="bilinear")
 
    if update_mem is not None:
            update_mem("after computing patch_M and patch_Mg")

    
    return patch_M, coordinates_M, grid_torch_moved, grid_array_moved


def plot_result(delta,img_M,img_T,ref_affine,ref_shape,
                quiet=False,
                grid_dims = [0,1,2],
                update_mem=None,
                skip=[]):
    w2t_M = img_M.A_world_2_torch
    w2a_M = img_M.A_world_2_array
    w2t_T = img_T.A_world_2_torch

    
    
    #grid = tls.create_grid(img_T.array_size,device=dev)*img_T.array_size[None,None,None,:]#.shape
    #coordinates_T = tls.mm_At_l2c(grid[None,...],img_T.affine[None,...])
    
    if update_mem is not None:
        update_mem("plot_result init")

    dev = img_T.affine.device
    ref_shape_ = ref_shape.to(device=dev)
    ref_affine_ = ref_affine.to(device=dev)
    
    if tls.PW_NEW_ARRAY_MAP:
        grid = tls.create_grid(ref_shape_,device=dev)*(ref_shape_[None,None,None,:]-1)
    else:
        grid = tls.create_grid(ref_shape_,device=dev)*(ref_shape_[None,None,None,:])
    coordinates_T = tls.mm_At_l2c(grid[None,...],ref_affine_[None,...])
    
    #print(coordinates_T[0,0,:,150,150])
    
    if update_mem is not None:
        update_mem("after computing coordinates_T")
    
    coordinates_M = coordinates_T + torch.nn.functional.interpolate(delta, size=coordinates_T.shape[2:], mode='trilinear', align_corners=True)
    
   # print(coordinates_T[0,0,:,150,150])
  #  print(coordinates_M[0,0,:,150,150])
    
    if update_mem is not None:
        update_mem("after computing coordinates_M")

    if tls.PW_NEW_ARRAY_MAP:
        grid_ = tls.create_grid(img_M.array_size,device=dev)*(img_M.array_size[None,None,None,:]-1)#tls.tt(coordinates_M.shape[2:],device=dev)[None,None,None,:]
    else:
        grid_ = tls.create_grid(img_M.array_size,device=dev)*img_M.array_size[None,None,None,:]#tls.tt(coordinates_M.shape[2:],device=dev)[None,None,None,:]
        
        
    grid_vis_ = grid_.clone()
    grid_vis = torch.zeros_like(grid_vis_[...,0])
    if 0 in grid_dims:
        grid_vis = torch.maximum(grid_vis , (grid_vis_[...,0].round() % 15 == 0).to(dtype=torch.float32))
    if 1 in grid_dims:
        grid_vis = torch.maximum(grid_vis , (grid_vis_[...,1].round() % 15 == 0).to(dtype=torch.float32))
    if 2 in grid_dims:
        grid_vis = torch.maximum(grid_vis , (grid_vis_[...,2].round() % 15 == 0).to(dtype=torch.float32))

    g_img = img_M.tensor.clone()
    g_img = grid_vis[None,...]*0.1*g_img.amax()

    if update_mem is not None:
        update_mem("after computing crid image")
    
    grid_torch = tls.mm_At_c2l(coordinates_M,w2t_M)
    
    if not "grid_array_moved" in skip:
        grid_array_moved = tls.mm_At_c2l(coordinates_M,w2a_M)
    else:
        grid_array_moved = None
    
    

    patch_M = pch.gather_patches(img_M.tensor,                             
                       grid_torch,
                       padding_mode="zeros",
                       mode="bilinear")
    patch_Mg = pch.gather_patches(g_img,
                       grid_torch,
                       padding_mode="zeros",
                       mode="bilinear")

    if update_mem is not None:
            update_mem("after computing patch_M and patch_Mg")

    grid_torch_moved = grid_torch.clone()

    coordinates_M = coordinates_T 
    
    #print(coordinates_T[0,0,:,150,150])
   # print(coordinates_M[0,0,:,150,150])
    
    grid_torch = tls.mm_At_c2l(coordinates_M,w2t_M)



    patch_M2 = pch.gather_patches(img_M.tensor,
                       grid_torch,
                       padding_mode="zeros",
                       mode="bilinear")
    
    if update_mem is not None:
            update_mem("after computing patch_M2 (target org)")
    
    
    grid_torch = tls.mm_At_c2l(coordinates_M,w2t_T)



    patch_T = pch.gather_patches(img_T.tensor,
                       grid_torch,
                       padding_mode="zeros",
                       mode="bilinear")
    
    if update_mem is not None:
            update_mem("after computing patch_T (target)")


    moved = patch_M[0,0,...,patch_M.shape[-1]//2].cpu()
    movedg = patch_Mg[0,0,...,patch_M.shape[-1]//2].cpu()
    #target = img_T.tensor[0,...,patch_M.shape[-1]//2].cpu()
    target = patch_T[0,0,...,patch_M.shape[-1]//2].cpu()
    target_org = patch_M2[0,0,...,patch_M.shape[-1]//2].cpu()
  #  print(moved.shape)
  #  print(movedg.shape)
  #  print(target.shape)
  #  print(target_org.shape)
    img1 = torch.cat([target,moved,movedg,target_org],dim=1)
    
    if not quiet:
        plt.imshow(torch.cat([target,moved,movedg,target_org],dim=1))
        plt.show()

    moved = patch_M[0,0,patch_M.shape[-3]//2,...].cpu()
    movedg = patch_Mg[0,0,patch_M.shape[-3]//2,...].cpu()
    #target = img_T.tensor[0,patch_M.shape[-3]//2,...].cpu()
    target = patch_T[0,0,patch_M.shape[-3]//2,...].cpu()
    target_org = patch_M2[0,0,patch_M.shape[-3]//2,...].cpu()
    
    img2 = torch.cat([target,moved,movedg,target_org],dim=1)
    
    if not quiet:
        plt.imshow(torch.cat([target,moved,movedg,target_org],dim=1))
        plt.show()
    
    if update_mem is not None:
            update_mem("after computing 2D previews")
    
    return patch_M, patch_Mg, patch_M2,patch_T, grid_torch_moved, grid_array_moved,img1,img2,coordinates_M




def plot_opt_graph(error_hists,errors_,total_error,epoch,it,num_scales,max_scale,main_only=True):
    history_length_ = 1000
    alpha_ =  0.9

    legend = ["all (sv)"]+["scale "+str(a) for a in range(num_scales)]+["scale "+str(max_scale-1)]+["smoothed last"]+["smoothed"]
    
  #  print("#######################")
    if True:
    #if len(errors_) > 0:
        error_hists[0] += [total_error]
        #print(num_scales)
        #print(len(error_hists),"   ",error_hists)
        for b in range(num_scales):
            
            er_ = 0 if (len(error_hists[b+1])==0 or error_hists[b+1][-1] is None) else (errors_[b] if errors_[b] is not None else error_hists[b+1][-1])
         #   print(b,'  ',er_)
            error_hists[b+1] += [er_]
          #  print(len(error_hists),"   ",error_hists)
#            print(error_hists[b+1])
        #error_hists[num_scales+1] += [errors_[max_scale-1]]
        #print(error_hists)
        #error_hists[num_scales+1] += [error_hists[max_scale-1][-1]]

      #  print(error_hists)
        error_hists[-1] += [error_hists[0][-1]] if len(error_hists[-1]) == 0 else [error_hists[-1][-1]*alpha_+error_hists[0][-1]*(1-alpha_)]
        #print(error_hists)
        #error_hists[-2] += [error_hists[0][-1]] if len(error_hists[-2]) == 0 else [error_hists[-2][-1]*alpha_+error_hists[num_scales+1][-1]*(1-alpha_)]
       # print(error_hists)
        
        if len(error_hists[0])>history_length_:
            for b in range(len(error_hists)):
                error_hists[b].pop(0)

    pdata = np.concatenate([np.array(a)[:,None] for a in error_hists],axis=1)

    if main_only:
        #pdata = pdata[:,[0,-3,-2,-1]]
        #legend = [legend[0],legend[-3],legend[-2],legend[-1]]
        pdata = pdata[:,[0,-1]]
        legend = [legend[0],legend[-1]]
        
    plt.plot(pdata)
    plt.title("epoch: "+str(epoch)+", iteration: "+str(it)+", error "+str(total_error))
    plt.legend(legend)
    plt.xticks([],"")
    plt.show()    
    


def aug_moving_img(img_M,augmentation_M):
    
    dim = img_M.dim
    dev = img_M.tensor.device
    
    aug_mat_M,_ = aug.draw_augmentation_mat(augmentation=augmentation_M,
                                        n_samples=1,
                                        dim=dim)
    T_center = torch.eye(dim+1)
    T_center[-1,:dim] = -img_M.center
    aug_mat_M = tls.mm(T_center,aug_mat_M[0,...])
    T_center[-1,:dim] = img_M.center
    aug_mat_M = tls.mm(aug_mat_M,T_center).to(device=dev)
    
    affine_M = tls.mm(img_M.affine[None,...],aug_mat_M[None,...])[0,...]
    
    return affine_M



def compute_validation_score(dev,
                             my_model,
                             set_out_scale,
                             dataset_validate,
                             scale_space_method,
                             augmentation_M,
                             patch_fun,
                             interpolation,
                             supervised=True,
                             unsupervised=False,
                             val_batch_size = 2):
    validation_loss = torch.nn.MSELoss()
    loss_mse = torch.nn.MSELoss()

    #set_out_scale = num_scales-1
    #set_out_scale = 0
    my_model = my_model.eval()
   # dev = my_model.device
    dim = my_model.dim
    
    num_scales = len(my_model.units)
    
    assert(set_out_scale<num_scales)

    
    errors_ = []
    error = torch.tensor(0.0,device=dev)

    errors_superised_ = []
    error_superised = torch.tensor(0.0,device=dev)

    with torch.no_grad():
        #set_out_scale = min(set_out_scale,num_scales-1)

        moving_imgs = []
        target_imgs_affine = []
        patches_ = []
        A_world_ = []
        A_p2p_ = []

        n_validation_imgs = len(dataset_validate.data)

        perm = torch.randperm(n_validation_imgs)[:val_batch_size]

        for t_id in perm.tolist():
            img_T = pch.pw_img(dataset_validate.data[t_id].tensor.to(device=dev),dataset_validate.data[t_id].affine.to(dev),scale_space_method)
            img_M = pch.pw_img(dataset_validate.data[t_id].tensor.to(device=dev),dataset_validate.data[t_id].affine.to(dev),"none")
            affine_M_ = aug_moving_img(img_M,augmentation_M)#,dim,dev)

            img_M_ = pch.pw_img(img_M.tensor, affine_M_,scale_space_method)

            moving_imgs += [img_M_]
            target_imgs_affine += [img_T.affine]

            patches__,patch_info = patch_fun(img_T,set_out_scale)

            patches_ += [patches__.clone()]
            A_world_ += [ patch_info["A_world"].clone()]
            A_p2p_ += [ patch_info["A_p2p"].clone()]

        patches_x = torch.cat(patches_,dim=0)
        A_world = torch.cat(A_world_,dim=0)
        A_p2p = torch.cat(A_p2p_,dim=0)

        ch_ids = patch_info["channel_ids"]
        voxel_resolution = patch_info["voxel_resolution"]
        input_channel_map = [patch_info["channel_map"][a] for a in range(len(patch_info["channel_map"]))]
        img_mask = patch_info["channel_mask"][0]
        coordinate_mask = patch_info["channel_mask"][1]
        scale_mask = patch_info["channel_scale_mask"]
        valid_mask = patch_info["channel_mask"][2]

        y_pred,_ = my_model(patches_x,A_world,A_p2p,voxel_resolution,
                                                set_out_scale = set_out_scale,
                                                channel_map = input_channel_map,
                                                extra_params={"moving_imgs":moving_imgs,
                                                              "padding_mode":"zeros",
                                                              "mode":interpolation,
                                                             # "patch_augmentation":patch_augmentation
                                                             })
        max_scale = set_out_scale + 1
        Preview = None

        


        for scale in range(max_scale):
                cmask = torch.logical_and(coordinate_mask, scale_mask==scale)
                coordinates_T = patches_x[:,cmask,...]

                vmask = torch.logical_and(valid_mask, scale_mask==scale)
                patch_Mask =  patches_x[:,vmask,...]   

                delta = y_pred[scale]
                coordinates_M = coordinates_T + delta

                num_imgs = len(moving_imgs)
                batch_size = coordinates_T.shape[0]
                batch_stride = batch_size // num_imgs
                assert(batch_stride*num_imgs == batch_size)

                patches_M = []
                coordinates_M_gt = []
                for indx, pw_img_M in enumerate(moving_imgs):
                    batch_start = indx * batch_stride
                    batch_end = batch_start + batch_stride
                    
                    if unsupervised:
                        grid_torch = tls.mm_At_c2l(coordinates_M[batch_start:batch_end,...],pw_img_M.A_world_2_torch)
                        patch_M_ = pch.gather_patches(pw_img_M.get_array(voxel_resolution[scale]),
                                           grid_torch,
                                           padding_mode="zeros",
                                           mode=interpolation)
                        patches_M += [patch_M_.clone()]

                    if supervised:
                        # SUPERVISED
                        T2M = tls.mm(torch.inverse(pw_img_M.affine),target_imgs_affine[indx])
                        coordinates_M_gt_ = tls.mm_At_c2c(coordinates_T[batch_start:batch_end,...],T2M[None,...])

                        coordinates_M_gt += [coordinates_M_gt_]


                if unsupervised:
                    patch_M = torch.cat(patches_M,dim=0)

                    imask = torch.logical_and(img_mask, scale_mask==scale)
                    patch_T =  patches_x[:,imask,...]   

                    val_error =  validation_loss(patch_M*patch_Mask,patch_T*patch_Mask)

                    error += val_error/max_scale
                    errors_ += [val_error.item()]


                if supervised:
                    # SUPERVISED                 
                    coordinates_M_gt = torch.cat(coordinates_M_gt,dim=0)
                    delta_gt = coordinates_M_gt - coordinates_T

                    delta_ = delta / voxel_resolution[0][None,:,None,None,None]
                    delta_gt_ = delta_gt / voxel_resolution[0][None,:,None,None,None]
                    val_error_super = loss_mse(delta_,-delta_gt_)

                    errors_superised_ += [val_error_super.item()]
                    error_superised += val_error_super/max_scale

                    
    my_model = my_model.train()
    if supervised and unsupervised:
        return errors_[-1],errors_superised_[-1]

    if supervised:
        return errors_superised_[-1]

    if unsupervised:
        return errors_[-1]
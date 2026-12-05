#from monai.losses import GlobalMutualInformationLoss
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
from .networks import Unet,Affine_Net,RegTempNet,StackMorph_Affine_Net
import torch.nn.functional as F
import matplotlib.pyplot as plt
from monai.networks.blocks import DVF2DDF
from monai.networks.nets import RegUNet,LocalNet,GlobalNet





class reg_forward_class(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.profile = False
        self.profile_data = {}
       # self.V2D = DVF2DDF(num_steps=7, mode='bilinear', padding_mode='zeros')
    
    def reg_forward(self,model, 
                     patches_img,
                      patches_features,
                      A_world,
                      A_p2p,
                      voxel_resolution,
                      scale,
                      channel_map,
                      verbosity=0,
                      extra_params=None):
        
        

        if self.profile:
            self.profile_data["patching"] = 0
            self.profile_data["net"] = 0
            self.profile_data["other"] = -time.time()
            self.profile_data["test"] = 0
            
           # self.profile = False
            
        dim = model.dim
        
        
        
        pw_img_M_list = extra_params["moving_imgs"]
        aug_fun = extra_params["patch_augmentation"] if "patch_augmentation" in extra_params else None
        
        patch_channels_M = extra_params["patch_channels_M"] if "patch_channels_M" in extra_params else None
        
        stop_gradient = extra_params["stop_gradient"] if "stop_gradient" in extra_params else True
        v2d = extra_params["v2d"] if "v2d" in extra_params else False
        v2d2 = extra_params["v2d2"] if "v2d2" in extra_params else False
        assert(not v2d)
        assert(not v2d2)
        
        training_mode = extra_params["training_mode"] if "training_mode" in extra_params else "normal"

        keep_inputs = extra_params["keep_inputs"] if "keep_inputs" in extra_params else False
        
        debug = extra_params["debug"] if "debug" in extra_params else False
        
        
        #assert(not debug)
        
        post_mat = extra_params["post_mat"] if "post_mat" in extra_params else None
                
        #print(training_mode)
        #print(channel_map)
        delta_mask = None
        if training_mode == "self_supervised_wobble":
            #delta_mask = torch.tensor(np.where(np.array(channel_map) == "warp")[0])
            delta_mask = (channel_map == pch.R_ID.ID_WARP)
         #   print(delta_mask)
            
        
        num_imgs = len(pw_img_M_list)
        batch_size = patches_img.shape[0]
        batch_stride = batch_size // num_imgs
        assert(batch_stride*num_imgs == batch_size)
        
        normalize_inputs = extra_params["normalize_inputs"] if "normalize_inputs" in "normalize_inputs" else False
        
        
        #coord_mask = torch.tensor(np.where(np.array(channel_map) == "coord")[0])
        #img_mask = torch.tensor(np.where(np.array(channel_map) == "img")[0])
        
        coord_mask = (channel_map == pch.R_ID.ID_COORD)
        img_mask = (channel_map == pch.R_ID.ID_IMG)
        
       # print(channel_map)
        
        prev_delta = None
        if pch.R_ID.ID_DELTA in channel_map:
        #if "delta" in channel_map:
            #prev_delta = torch.tensor(np.where(np.array(channel_map) == "delta")[0])
            prev_delta = (channel_map == pch.R_ID.ID_DELTA)
        

            
        patches_M = []
        for indx, pw_img_M in enumerate(pw_img_M_list):
            
            batch_start = indx * batch_stride
            batch_end = batch_start + batch_stride
            
            dev = pw_img_M.tensor.device
    
            w2t_M = pw_img_M.A_world_2_torch
            
    
            
            coordinates_T = patches_img[batch_start:batch_end,coord_mask,...]
            #patch_T = patches_img[batch_start:batch_end,img_mask,...]
    
            #if scale[0] > 0:
          #      1
    
          #  coordinates_M = coordinates_T
            
            #if prev_delta is not None:
                #coordinates_M += patches_features[batch_start:batch_end,:dim,...].detach()#patches_img[batch_start:batch_end,prev_delta,...]
            #    coordinates_M += patches_img[batch_start:batch_end,prev_delta,...]#patches_img[batch_start:batch_end,prev_delta,...]
            
    
            if patches_features is None:
                coordinates_M = coordinates_T
            else:
                #if stop_gradient:
             #   if v2d:
              #      coordinates_M = coordinates_T + self.V2D(patches_features[batch_start:batch_end,:dim,...].detach())
                    #delta = self.V2D(delta)
               # else:
                    coordinates_M = coordinates_T + patches_features[batch_start:batch_end,:dim,...].detach()
                #else:
                #    coordinates_M = coordinates_T + patches_features[batch_start:batch_end,:dim,...]
                
            if prev_delta is not None:
                coordinates_M += patches_img[batch_start:batch_end,prev_delta,...]
                
            if training_mode == "self_supervised_wobble":
                #print("wobble")
                coordinates_M += patches_img[batch_start:batch_end,delta_mask,...]
    
            
    
            #grid = coordinates_M.detach()
            grid = coordinates_M
    
            
            grid_torch = tls.mm_At_c2l(grid,w2t_M)
    
          #  print("reg_forward voxel_resolution :",voxel_resolution )
          
            src_M = pw_img_M.get_array(voxel_resolution)
            
            if self.profile:
                patch_start = time.time()
                #self.profile_data["other"] += time.time()
                #self.profile_data["patching"] = -time.time()
            
            patch_M = pch.gather_patches(src_M if patch_channels_M is None else src_M[patch_channels_M,...],
                               grid_torch,
                               padding_mode=extra_params["padding_mode"],
                               mode=extra_params["mode"])
            
            if self.profile:
                self.profile_data["patching"] += time.time() - patch_start
                
            patches_M += [patch_M]
    
   
    
    
        
        patch_T = patches_img[:,img_mask,...]
        
        
        #inputs = torch.cat([patch_T,patch_M],dim=1)
        patches_M_ = torch.cat(patches_M,dim=0)
        
        
        #print(patch_T.shape)
        #print(patches_M_.shape)
        
        if aug_fun is not None:
            
            inputs = torch.cat([aug_fun(patch_T),aug_fun(patches_M_)],dim=1)
        else:
            inputs = torch.cat([patch_T,patches_M_],dim=1)
    
    
        if debug:
            if not "_debug_inputs_" in extra_params:
                extra_params["_debug_inputs_"] = {}
            extra_params["_debug_inputs_"][scale[0]] = inputs.clone() 
    
        if normalize_inputs:
            #print("uhh")
            inputs = torch.nn.functional.instance_norm(inputs)


        if keep_inputs:
            if not "_inputs_" in extra_params:
                extra_params["_inputs_"] = {}
            extra_params["_inputs_"][scale[0]] = inputs.clone() 
#            extra_params["inputs"] = inputs.clone() 




        if self.profile:
            self.profile_data["net"] = -time.time()
            
            
       # print("IN:",inputs.shape)
        delta = model.model(inputs,scale)
        #print("OU:",inputs.shape)
        
        if self.profile:
            self.profile_data["net"] += time.time()
                          
            
   

            
        if not "_delta_" in extra_params:
            extra_params["_delta_"] = {}
        extra_params["_delta_"][scale[0]] = delta.clone() 
        
        
       # if v2d2:
      #      delta = self.V2D(delta)



            
        if post_mat is not None:
            if len(post_mat.shape)==2:
                delta = tls.mm_At_c2c(delta,post_mat[None,...].to(device=coordinates_M.device))
            else:
                delta = tls.mm_At_c2c(delta,post_mat[None,scale[0],...].to(device=coordinates_M.device))
        
        if debug:
            if not "_delta_raw_" in extra_params:
                extra_params["_delta_raw_"] = {}
            extra_params["_delta_raw_"][scale[0]] = delta.clone() 
       # print("diff: ",(patch_T-patches_M_).abs().sum())
       # print("delta diff: ",(delta).abs().sum())
        

        
        #if self.profile:
        #    self.profile_data["test"] = -time.time()  
        
        
        if model.patch_size_t.device != dev:
            model.patch_size_t = model.patch_size_t.to(device=dev)
        #blub = model.patch_size_t.to(device=dev)
        
        #if self.profile:
        #    self.profile_data["test"] += time.time()
        # No offsets here. We just want the relative displacements "oriented" 
        # maybe model.patch_size_t-1 ?
        #scale_mat = torch.diag_embed(1.0/model.patch_size_t).to(device=dev)
        #scale_mat = torch.diag_embed((1.0/model.patch_size_t.to(device=dev)))
        #print(scale_mat)
        scale_mat = torch.diag((1.0/model.patch_size_t))
        #print(scale_mat)
        
        

        
        A_delta_2_world = tls.mm(scale_mat[None,None,...],A_world[...,None,:dim,:dim])
        
        
        
        
        coordinates_R = tls.mm_A_c2c(delta,A_delta_2_world[:,0,...])


        
        
        if debug:
            if not "_delta_update_world_" in extra_params:
                extra_params["_delta_update_world_"] = {}
            extra_params["_delta_update_world_"][scale[0]] = coordinates_R.clone() 
        #print(scale)
        #coordinates_R[:,0,...] -= 50/scale[1]
        #coordinates_R[:,1,...] -= -25/scale[1]
    
            
        #if patches_features is not None and "ins_feats" not in channel_map:
        if (patches_features is not None) and (pch.R_ID.ID_INS_FEATS not in channel_map):
            #coordinates_R += patches_features[:,:dim,...]
            if stop_gradient:
                coordinates_R += patches_features[:,:dim,...].detach()
            else:
                coordinates_R += patches_features[:,:dim,...]
        
        if debug:
            if not "_delta_world_" in extra_params:
                extra_params["_delta_world_"] = {}
            extra_params["_delta_world_"][scale[0]] = coordinates_R.clone()
        
        result = torch.cat([coordinates_R,patch_T],dim=1)
    
    
    
        if self.profile:
            self.profile_data["other"] += time.time() - (self.profile_data["net"]+self.profile_data["patching"])
            
        return result,extra_params  
    





        

class Reg_pw_MONAI(pw_model):
    def __init__(self, 
                  # these parameters will be filled in by patchwork
                  in_channels_img,
                  in_channels_features,
                  out_channels,
                  dim,
                  patchwork_info,
                  patch_size,
                  name,
                  # from here we can add our own parameters
                  net_params = {},
                  network_type = "LocalNet",
                  velocity2displacement = False,
                  type_id = "",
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
            self.v2d = velocity2displacement
            self.fwd = reg_forward_class()
            self.type_id  = type_id 
            
            if network_type == "RegUNet":
                self.model_ = RegUNet(spatial_dims=dim,
                                      in_channels=2,
                                      out_channels=out_channels,
                                      **net_params)
            elif network_type == "GlobalNet":
                self.model_ = GlobalNet(
                                      image_size=self.patch_size_t.tolist(),
                                      spatial_dims=dim,
                                      in_channels=2,
                                      **net_params)
                
                
            elif network_type == "LocalNet":
                self.model_ = LocalNet(spatial_dims=dim,
                                      in_channels=2,
                                      out_channels=out_channels,
                                      **net_params)
            else:
                raise NotImplementedError()
            
            print("Monai network:",network_type)
            
            class Wrapper(torch.nn.Module):
                def __init__(self,model,v2d):
                    super().__init__()
                    self.model = model.model_
                    self.dim = model.dim
                    self.patch_size_t = model.patch_size_t
                    self.v2d = v2d
                    if v2d:
                        print("using MONAI DVF2DDF")
                        self.V2D = DVF2DDF(num_steps=7, mode='bilinear', padding_mode='zeros')

                    
                def forward(self,in_x,scale):
                    if self.v2d:
                        return self.V2D(self.model(in_x))
                    return self.model(in_x)
            
            self.model = Wrapper(self,velocity2displacement) 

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



class UnetV2D(torch.nn.Module):
    def __init__(self,in_channels ,
                    out_channels,
                    dim,
                    patch_size,
                    params,
                    dvf2ddf,
                    steps=7):
        super().__init__()
        self.dim = dim
        self.dvf2ddf = dvf2ddf
        self.patch_size_t = tls.tt(patch_size)
        self.model = Unet(in_channels = in_channels,
                                    out_channels = out_channels,
                                    dim=dim,
                                    patch_size=patch_size,
                                    **params,
                                    )
        self.steps = steps
        if dvf2ddf:
            self.grid = None
        #    self.V2D = DVF2DDF(num_steps=7, mode='bilinear', padding_mode='border')
            print("using DVF 2 DDF layer")

        
    def forward(self,in_x,scale):
        if self.dvf2ddf:
            
            #print("using DVF 2 DDF layer")
            dvf = self.model(in_x,scale)
            patch_size = dvf.shape[2:]
            patch_size_t = tls.tt(patch_size,device=dvf.device)
            
            if self.grid is None or in_x.device != self.grid.device or torch.any(tls.tt(self.grid.shape)!=tls.tt(self.grid.shape)):
               # print("resizing grid")
                self.grid = tls.create_grid(patch_size,device=dvf.device,cat_tail=False)*(patch_size_t[None,:,None,None,None]-1)

            A = pch.map_2_torch(patch_size_t)
                
           
            scale = 1.0/(2**self.steps)
            ddf = scale * dvf
            for a in range(self.steps):
                coords_torch = tls.mm_At_c2l(self.grid+ddf,A )
                ddf = ddf+ torch.nn.functional.grid_sample(
                                  ddf,
                                  coords_torch,
                                  mode = "bilinear",
                                  padding_mode = "border",
                                  align_corners=True)


            return ddf
        else:
            return self.model(in_x,scale)
            
class Reg_pw_VM(pw_model):
    def __init__(self, 
                  # these parameters will be filled in by patchwork
                  in_channels_img,
                  in_channels_features,
                  out_channels,
                  dim,
                  patchwork_info,
                  patch_size,
                  name,
                  # from here we can add our own parameters
                  network_type = "unet",
                  params = {},
                  velocity2displacement = False, #IGNORED
                  dvf2ddf = False,
                  type_id = "",
                  ):
            super().__init__(in_channels_img,
                  in_channels_features,
                  out_channels,
                  dim,
                  patchwork_info,
                  patch_size)
            
            
            #assert(False)
            self.patch_size_t = tls.tt(patch_size)
            #self.patch_size = patch_size
            self.patchwork_info = patchwork_info
            self.dim = dim
           # self.v2d = velocity2displacement
            self.fwd = reg_forward_class()
            self.type_id  = type_id
            
           # dvf2ddf = True
            
          
                
           
            self.model = UnetV2D(in_channels = in_channels_img,
                                            out_channels = out_channels,
                                            dim=dim,
                                            patch_size=patch_size,
                                            params=params,
                                            dvf2ddf=dvf2ddf,
                                            )
                
                    
       
            self.debug_patches = {}
            self.debug_delta = {}
            #self.model = self.wrapper.model
            
            
        
    def forward(self, patches_img,
                      patches_features,
                      A_world,
                      A_p2p,
                      voxel_resolution,
                      scale,
                      channel_map,
                      verbosity=0,
                      extra_params=None):
        
        
        
       # return self.fwd.reg_forward(self.wrapper, 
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
    



class Reg_pw_Affine(pw_model):
    def __init__(self, 
                  # these parameters will be filled in by patchwork
                  in_channels_img,
                  in_channels_features,
                  out_channels,
                  dim,
                  patchwork_info,
                  patch_size,
                  name,
                  # from here we can add our own parameters
                  grid_res = 1,
                  pyramid = True,
                  global_weight_norm = False,
                  depth = 5,
                  feat_fun = lambda d : 32*(d+1),
                  num_labels = None,
                  type_id = "",
                  out_is_last=False
                  ):
            super().__init__(in_channels_img,
                  in_channels_features,
                  out_channels,
                  dim,
                  patchwork_info,
                  patch_size)
            
            self.patch_size_t = tls.tt(patch_size)
            self.patchwork_info = patchwork_info
            self.num_labels = num_labels
            self.dim = dim
            self.type_id  = type_id 
           

            self.model = Affine_Net(
                                        in_channels = in_channels_img,
                                         patch_size_t=self.patch_size_t.clone(),
                                         dim=dim,
                                         feat_fun = feat_fun,
                                         depth = depth,
                                         grid_res = grid_res,
                                         pyramid = pyramid,
                                         global_weight_norm= global_weight_norm,
                                         out_is_last=out_is_last,
                                        )
        
            
            self.fwd = reg_forward_class()
          
    
        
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
    
    

class Reg_pw_StackMorphAffine(pw_model):
    def __init__(self, 
                  # these parameters will be filled in by patchwork
                  in_channels_img,
                  in_channels_features,
                  out_channels,
                  dim,
                  patchwork_info,
                  patch_size,
                  name,
                  # from here we can add our own parameters
                  depth = 5,
                  feat_fun = lambda d : 32*(d+1),
                  num_labels = None,
                  type_id = "",
                  ):
            super().__init__(in_channels_img,
                  in_channels_features,
                  out_channels,
                  dim,
                  patchwork_info,
                  patch_size)
            
            self.patch_size_t = tls.tt(patch_size)
            self.patchwork_info = patchwork_info
            self.num_labels = num_labels
            self.dim = dim
            self.type_id  = type_id 
            assert(dim==3)

            self.model = StackMorph_Affine_Net(
                                        in_channels = in_channels_img,
                                         patch_size_t=self.patch_size_t.clone(),
                                         feat_fun = feat_fun,
                                         depth = depth,
                                        )
        
            
            self.fwd = reg_forward_class()
          
    
        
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
    
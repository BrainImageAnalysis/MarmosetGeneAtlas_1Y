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
from .networks_old import simple_ND_UNET,simple_ND_Encoder,simple_ND_Regnet,Fourier_Net,affine_reg_net,affine_reg_net_simple,affine_reg_net_4x4
from .networks_experimental import split_ND_UNET 
import torch.nn.functional as F
import matplotlib.pyplot as plt
from monai.networks.blocks import DVF2DDF
from monai.networks.nets import RegUNet,LocalNet,GlobalNet
from .registration_multibatch import reg_forward_class

 
        
        

class my_pw_MONAI(pw_model):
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



class local_affine_simple(pw_model):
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
                  upscale = "upscale_conv",
                  downscale = "down_k3",
                  mode = "3x3",
                  depth = 5,
                  feat_fun = lambda d : 32*(d+1),
                  num_labels = None,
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
            
            
            
            self.fwd = reg_forward_class()
            
            
            
            self.model = affine_reg_net_simple(
                                        in_channels = in_channels_img,
                                         patch_size_t=self.patch_size_t.clone(),
                                         dim=dim,
                                         downscale = downscale,
                                         mode = mode,
                                         feat_fun = feat_fun,
                                         depth = depth,
                                         )
        
            
    
        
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


class local_affine(pw_model):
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
                  mode="mexp_inter",
                  upscale = "upscale_conv",
                  downscale = "down_k3",
                  depth = 5,
                  feat_fun = lambda d : 32*(d+1),
                  num_labels = None,
               #  output_act = 'LeakyReLU',
              #   output_norm = 'BatchNorm'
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
            
            
            
            #self.name = name
         
            
            net = affine_reg_net

            if mode == "4x4":
                print("using 4x4")
                net = affine_reg_net_4x4
                      
            self.model = net(
                                        in_channels = in_channels_img,
                                         patch_size_t=self.patch_size_t.clone(),
                                         dim=dim,
                                         downscale = downscale,
                                         feat_fun = feat_fun,
                                         depth = depth,
                                         grid_res = grid_res,
                                         pyramid = pyramid,
                                         global_weight_norm= global_weight_norm,
                                         mode = mode,
                                        #output_act=output_act,
                                        #output_norm=output_norm
                                        )
        
            
            self.debug_patches = {}
            self.debug_delta = {}
            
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
    

class my_pw_batch_model(pw_model):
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
                  #upscale = "upscale_conv",
                  #downscale = "down_k3",
                  network_type = "unet",
                  params = {},
                  #depth = 5,
                  #encoder_steps = 5,
                  #decoder_steps = 2,
                  #feat_fun = lambda d : 32*(d+1),
                  #num_labels = None,
                  #use_all_outputs = False,
                  #use_all_outputs_fact = 4,
                  #K = 6,
                  velocity2displacement = False,
                  ):
            super().__init__(in_channels_img,
                  in_channels_features,
                  out_channels,
                  dim,
                  patchwork_info,
                  patch_size)
            
            self.patch_size_t = tls.tt(patch_size)
            self.patchwork_info = patchwork_info
           # self.num_labels = num_labels
            self.dim = dim
            self.v2d = velocity2displacement
            self.fwd = reg_forward_class()
            
          
            if network_type == "unet":
                self.model_ = simple_ND_UNET(in_channels = in_channels_img,
                                            out_channels = out_channels,
                                            dim=dim,
                                            **params,
                                            #feat_fun=feat_fun,
                                            #upscale = upscale,
                                            #downscale = downscale,
                                            #depth = depth
                                            )
            
            if network_type == "splitnet":
                self.model_ = split_ND_UNET(in_channels = in_channels_img,
                                            out_channels = out_channels,
                                            dim=dim,
                                            **params,
                                            #feat_fun=feat_fun,
                                            #upscale = upscale,
                                            #downscale = downscale,
                                            #depth = depth
                                            )
            
                
            elif network_type == "reg-unet":
                self.model_ = simple_ND_Regnet(in_channels = in_channels_img,
                                            out_channels = out_channels,
                                            patch_size_t = self.patch_size_t,
                                            dim=dim,
                                            #feat_fun=feat_fun,
                                            #upscale = upscale,
                                            #downscale = downscale,
                                            #encoder_steps = encoder_steps,
                                            #decoder_steps = decoder_steps,
                                            #use_all_outputs = use_all_outputs,
                                            #use_all_outputs_fact = use_all_outputs_fact
                                            **params,
                                     )

            elif network_type == "FFT":
                self.model_ = Fourier_Net(in_channels = in_channels_img,
                                            out_channels = out_channels,
                                            patch_size_t = self.patch_size_t,
                                            dim=dim,
                                            #feat_fun=feat_fun,
                                            #downscale = downscale,
                                            #K=K,
                                            **params,
                                     )
            
            
            
            class Wrapper:
                def __init__(self,model,v2d):
                    self.model = model.model_
                    self.dim = model.dim
                    self.patch_size_t = model.patch_size_t
                    self.v2d = v2d
                    if v2d:
                        print("using MONAI DVF2DDF")
                        self.V2D = DVF2DDF(num_steps=7, mode='bilinear', padding_mode='border')

                    
                def model(self,in_x,scale):
                    if self.v2d:
                        return self.V2D(self.model_(in_x))
                    return self.model_(in_x)
            
            self.wrapper = Wrapper(self,velocity2displacement) 
            #self.dummy.model = lambda in_x,scale : self.model(in_x)
            
            print("multibatch !")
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
        
        return self.fwd.reg_forward(self.wrapper, 
                        patches_img, 
                        patches_features, 
                        A_world, 
                        A_p2p, 
                        voxel_resolution, 
                        scale, 
                        channel_map,
                        verbosity,
                        extra_params)    
        
        

        

class my_affine_pw_batch_model(pw_model):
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
                      upscale = "upscale_conv",
                      downscale = "down_k3",
                      depth = 5,
                      feat_fun = lambda d : 32*(d+1),
                      num_labels = None,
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

                self.model = simple_ND_Encoder(in_channels = in_channels_img,
                                            out_channels = dim*dim+dim,
                                            patch_size_t=self.patch_size_t.clone(),
                                           # time_embedding = True,
                                            dim=dim,
                                            downscale = downscale,
                                            feat_fun = feat_fun,
                                            depth = depth)
                
                #self.model.model_dict["out"].conv.bias.data.fill_(0.0)
                self.debug_ = {}


        def forward(self, patches_img,
                          patches_features,
                          A_world,
                          A_p2p,
                          voxel_resolution,
                          scale,
                          channel_map,
                          verbosity=0,
                          extra_params=None):
            
            
            dim = self.dim
            pw_img_M_list = extra_params["moving_imgs"]
            num_imgs = len(pw_img_M_list)
            batch_size = patches_img.shape[0]
            batch_stride = batch_size // num_imgs
            assert(batch_stride*num_imgs == batch_size)
            
            coord_mask = torch.tensor(np.where(np.array(channel_map) == "coord")[0])
            img_mask = torch.tensor(np.where(np.array(channel_map) == "img")[0])
            
            patches_M = []
            for indx, pw_img_M in enumerate(pw_img_M_list):
                
                batch_start = indx * batch_stride
                batch_end = batch_start + batch_stride
                
                dev = pw_img_M.tensor.device
        
                w2t_M = pw_img_M.A_world_2_torch
                
        
                
                #coordinates_T = patches_img[batch_start:batch_end,coord_mask,...]
                #patch_T = patches_img[batch_start:batch_end,img_mask,...]
        
                if patches_features is None:
                    coordinates_M = patches_img[batch_start:batch_end,coord_mask,...]
                else:
                    #coordinates_M = patches_img[batch_start:batch_end,coord_mask,...] + patches_features[batch_start:batch_end,:dim,...]
                    coordinates_M = patches_img[batch_start:batch_end,coord_mask,...] + patches_features[batch_start:batch_end,:dim,...].detach()
                    
        
                grid = coordinates_M.detach()
        
                
                grid_torch = tls.mm_At_c2l(grid,w2t_M)
        
                patch_M = pch.gather_patches(pw_img_M.get_array(voxel_resolution),
                                   grid_torch,
                                   padding_mode=extra_params["padding_mode"],
                                   mode=extra_params["mode"])
                patches_M += [patch_M.clone()]

            patch_T = patches_img[:,img_mask,...]
            inputs = torch.cat([patch_T,torch.cat(patches_M,dim=0)],dim=1)
#            inputs = torch.cat([patch_T,patch_M],dim=1)
            
            affine_params = self.model(inputs)
            
            #unit_grid = tls.create_grid(self.patch_size_t,device=dev)
            unit_grid = tls.create_grid(self.patch_size_t,device=dev)
            unit_grid_c = tls.create_grid(self.patch_size_t,device=dev,cat_tail=False)
            
           # print(affine_params.shape)
            
            bs = affine_params.shape[0]
            if self.dim == 3:
                if True:
                    A_ = torch.matrix_exp(0.25*affine_params[:,:dim*dim,0,0,0].reshape([bs,dim,dim]))    
                else:
                    A_ = affine_params[:,:dim*dim,0,0,0].reshape([bs,dim,dim])
                    A_ += torch.eye(dim).to(device=dev)[None,...]
                t = affine_params[:,dim*dim:,...]
            else:
                A_ = affine_params[:,:dim*dim,0,0].reshape([bs,dim,dim])
                assert(False)
                
           
            delta = tls.mm_A_l2c(unit_grid[None,...]-0.5,A_)+0.5 +0.1*t -  unit_grid_c[None,...]
            coordinates_R = tls.mm_A_c2c(delta,A_world[...,:dim,:dim])
            
            
            if False:
                self.debug_[scale]= {
                    "unit_grid":unit_grid.clone(),
                    "unit_grid_c":unit_grid_c.clone(),
                    "coordinates_T":patches_img[batch_start:batch_end,coord_mask,...].clone(),
                    "A_":A_.clone(),
                    "t":t.clone(),
                    "delta":delta.clone(),
                    "coordinates_R":coordinates_R.clone(),
                    #"coordinates_R_":coordinates_R_.clone(),
                    "A_world":A_world.clone()}
        
          
            if patches_features is not None:
                #coordinates_R += patches_features[:,:dim,...]
                coordinates_R += patches_features[:,:dim,...].detach()
                    
            return coordinates_R ,extra_params        
        
        
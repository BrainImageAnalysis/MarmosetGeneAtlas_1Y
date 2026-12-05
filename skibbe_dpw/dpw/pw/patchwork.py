import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
#from collections import OrderedDict

import matplotlib.pyplot as plt
#import torch.optim as optim
import math
import random
import inspect
import time
import torch.nn as nn
import time
from datetime import date
import torch.optim as optim
import types
import copy
from . import augment as aug
#from .layers import layersND
#from . import pw_debug
#%%

from . import tools as tls
#from . import data as pw_data
from .tools import pw_debug
#from .patching import get_patches
from . import patching as pch
    
#from .patch import patchwriter
from .settings import pw_settings 

class pw_model(nn.Module):
    def __init__(self, 
                  in_channels_img,
                  in_channels_features,
                  out_channels,
                  dim,
                  patchwork_info,
                  patch_size,
                  verbosity=0,
                  name="",
                  **kwargs,
                  ):
            super().__init__()
           #print(patchwork_info["forwarded_inputs"])
            if patchwork_info["scale"]!=0:#patchwork_info["max_scale"]:
                if len(patchwork_info["forwarded_inputs"])<1:
                    print("warning: Patchwork instance {}/{} does not use inputs from previous instances.".format(
                        patchwork_info["scale"],
                        patchwork_info["max_scale"]))
                    print("warning: Check if this is in purpose.")
            
    def reset_parameters(self):
        pass
    
    def forward(self, patches_img,
                      patches_features,
                      A_world,
                      A_p2p,
                      voxel_resolution=None,
                      scale=None, # list [current scale, max scale]
                      channel_map=None,
                      verbosity=0,
                      extra_params=None):
        raise NotImplementedError()
       
        
        
class pw_model_delta(pw_model):
    def __init__(self, 
                  in_channels_img,
                  in_channels_features,
                  out_channels,
                  dim,
                  patchwork_info,
                  patch_size,
                  verbosity=0,
                  name="",
                  **kwargs,
                  ):
            super().__init__(in_channels_img,
                  in_channels_features,
                  out_channels,
                  dim,
                  patchwork_info,
                  patch_size,
                  verbosity=0,
                  name="",
                  **kwargs)
        
    def forward(self, patches_img,
                      patches_features,
                      A_world,
                      A_p2p,
                      voxel_resolution=None,
                      scale=0,
                      channel_map=None,
                      verbosity=0,
                      extra_params=None):
           
        if patches_features is None:
            return patches_img.clone(),extra_params
        else:
            return torch.cat([patches_img,patches_features],axis=1),extra_params




class pw(nn.Module):
            
    def get_n_parameters(self,trainable=True):
        return tls.get_n_parameters(self,trainable=trainable)
        
    def get_device(self):
        #print(self.parameters())
        try:
            return "cuda" if next(self.parameters()).is_cuda else "cpu"
        except:
            return  "cpu"
        
    def __init__(self,pw_layout={
            "in_channels":1,
            "dim":2,
            "mode":"normal",
            "labels":None,
            "patch_size":(32,),
            "scales":
                [
                    {"fout":1,"params":{"example_param":[16,32,64]},"arc":pw_model_delta,"fin":[0,1]},
                    {"fout":1,"params":{"example_param":[16,32,64]},"arc":pw_model_delta,"fin":[1]},
                ]
            },
                grid_crop='default',
                optimize_units=False,
                verbosity=0,
                multi_gpu=False):
        super().__init__()
        
        if multi_gpu:
            NotImplementedError()


        
        coarsest_layer = len(pw_layout["scales"])
        self.depth = coarsest_layer
        
        self.units = torch.nn.ModuleList()
        self.verbosity = verbosity

        self.im_mod = pw_layout["in_channels"]
        self.dim = pw_layout['dim']

        if grid_crop == "default":
            grid_crop = "bilinear"
            
        print("grid_crop:",grid_crop)
        #self.scatterer = tls.scatterer()
        self.grid_crop = grid_crop
        
        self.grid = None
        
        self.unit_in = []

        for s in range(coarsest_layer):
            lo = pw_layout['scales'][s]
            
            in_scales = lo['fin']

            in_channels_img = 0
            in_channels_features = 0
            for f in in_scales:
                if (f == s): 
                        in_channels_img = pw_layout["in_channels"] 
                else:
                        in_channels_features += pw_layout['scales'][f]["fout"]
            
            unit_ = lo['params']
            unit_['name'] = "s"+str(s)
            unit_['in_channels_img'] = in_channels_img
            unit_['in_channels_features'] = in_channels_features
            unit_['out_channels'] = lo['fout']
            unit_['dim'] = pw_layout['dim']
            unit_['patch_size'] = pw_layout['patch_size']
            
            #print("{} {}".format(in_scales,s))
            forwarded_inputs = [fs for fs in in_scales if fs != s]
            #forwarded_inputs = []
            
            unit_['patchwork_info'] = {"scale":s,
                                       "max_scale":coarsest_layer-1,
                                       "forwarded_inputs":forwarded_inputs}
            is_copy = ("copy" in pw_layout) and (s in pw_layout["copy"])
            if is_copy:
                st = pw_layout["copy"][s]
                print("scale {} shares the network with scale {}".format(s,st))
                unit = self.units[st]
            else:
                arc = lo["arc"]
                assert(inspect.isclass(arc))
                #print("###################")
                #print(arc)
               # print("###################")
                
                if optimize_units:
                    unit =  torch.compile(arc(**unit_))
                else:
                    unit =  arc(**unit_)
                    
                    

            if s == coarsest_layer-1:
                self.n_labels = lo['fout'] if ("labels" not in pw_layout or pw_layout["labels"] is None) else pw_layout["labels"] 
      
            self.units.append(unit)
            self.unit_in += [lo['fin']]
            
        self.reset_parameters()
        self.debug = []
        self.debug_data = {}
                
    def get_dim(self):
        return self.dim
    
    def get_offset(self):
         return self.units[0].get_offset()
     
    def reset_parameters(self):
        for l in self.units:
            if hasattr(l,'reset_parameters'):
                l.reset_parameters()
                
    def step(self,
             patch_batch,
             A_world_t,
             A_p2p,
             voxel_resolution,
             s,
             coarsest_level,
             outputs,
             padding_mode,
             channel_map,
             net_verbosity,
             extra_params):
        
            device = self.get_device()
            num_scales = len(self.units)
           # channel_stride = patch_batch.shape[1] // num_scales
            
            patch_size_t = tls.tt(patch_batch.shape[2:])
            
            #(tls.tt(self.grid.shape[2:])!=patch_size_t).any() or \
            if self.grid is None or \
               (tls.tt(self.grid.shape[:-1])!=patch_size_t).any() or \
               self.grid.device !=device:
                   self.grid = tls.create_grid(patch_size_t,device=device,cat_tail=True)
            
            t = patch_batch.to(device)
            
            #print(pw_settings.default_patch_forwarding_padding_mode)
            #print(padding_mode)
            #print(self.grid_crop)
            
            
            ins_img = None
            ins_feats = ()
            ins_info = ()
            for f in self.unit_in[s]:
                if (f == s):
                        ins_img = t
                        ins_info += (0,)*t.shape[1]
                elif A_p2p is not None:
                    assert(f<s)
                    ins_info += (f-s,)*outputs[f].shape[1]
                    for f2 in range(f,s):
                        A_p2p_t = A_p2p[:,f2+1,...]
                        grid_p2p = tls.mm_(self.grid,A_p2p_t)
                              
                        tmp2 = torch.nn.functional.grid_sample( 
                            outputs[f] if f2 == f else tmp2,
                            grid_p2p,
                            mode=self.grid_crop, 
                            padding_mode=padding_mode,
                            align_corners=True)#.reshape(out_shape)
                            
                    ins_feats += (tmp2,)
                    
            if len(ins_feats)>0:
                assert(ins_img is not None)
                ins_feats = torch.cat(ins_feats,dim=1)
            else:
                ins_feats = None
            
            
            #if A_p2p is None and "ins_feats" in channel_map:
            #        #pass
            #        ins_feats_mask = torch.tensor(np.where(np.array(channel_map) == "ins_feats")[0])
            #        ins_feats = patch_batch[:,ins_feats_mask,...]#.clone()
                    
            if A_p2p is None and pch.R_ID.ID_INS_FEATS in channel_map:
                    #pass
                    #ins_feats_mask = torch.tensor(np.where(np.array(channel_map) == "ins_feats")[0])
                    ins_feats_mask = (channel_map == pch.R_ID.ID_INS_FEATS)
                    ins_feats = patch_batch[:,ins_feats_mask,...]#.clone()
                
            if "keep_inputs" in self.debug:
                self.debug_data["ins_img"+str(s)] = ins_img
                self.debug_data["ins_feats"+str(s)] = ins_feats

          #  print("patches_img scale ",s,"  ",ins_img[:,0,...].amin(),"  ",ins_img[:,0,...].amax())
 #           if ins_feats is not None:
#                print("patches_features scale ",s,"  ",ins_feats[:,-1,...].amin(),"  ",ins_feats[:,-1,...].amax())

            if False:
                debug_out,extra = self.units[s](patches_img=ins_img,
                                     patches_features=ins_feats,
                                     A_world = A_world_t,
                                     A_p2p = A_p2p[:,s,...] if A_p2p is not None else None,
                                     voxel_resolution = voxel_resolution,
                                     scale = [s,coarsest_level],
                                     channel_map = channel_map,
                                     verbosity=net_verbosity,
                                     extra_params=extra_params)
    
                print("ins_img.shape:", ins_img.shape)
                if ins_feats is not None:
                    print("ins_feats.shape:", ins_feats.shape)
                    
                pt = ins_img[:,:,...].cpu()
                pt_y = debug_out[:,:,...].cpu()
                ind = torch.argmax(pt[:,0,...].sum(dim=(1,2))).item()
                if pt.shape[1] == 2:
                    plt.imshow(torch.cat([pt[ind,0,...],pt[ind,1,...]],dim=1))
                else:
                    plt.imshow(pt[ind,0,...])
                               
                plt.colorbar()
                plt.show()    
    
                if pt_y.shape[1] == 2:
                    plt.imshow(torch.cat([pt_y[ind,0,...],pt_y[ind,1,...]],dim=1))
                else:
                    plt.imshow(pt_y[ind,0,...])
                plt.colorbar()
                plt.show()     
                print("z:",extra_params["z"][0,...])
                    
            return self.units[s](patches_img=ins_img,
                                 patches_features=ins_feats,
                                 A_world = A_world_t,
                                 A_p2p = A_p2p[:,s,...] if A_p2p is not None else None,
                                 voxel_resolution = voxel_resolution,
                                 scale = [s,coarsest_level],
                                 channel_map = channel_map,
                                 verbosity=net_verbosity,
                                 extra_params=extra_params)
    
    def forward(self,
                patch_batch,
                A_world,
                A_p2p,
                voxel_resolution,
                padding_mode=pw_settings.default_patch_forwarding_padding_mode,
                set_out_scale=-1,
                channel_map = None,
                net_verbosity=0,
                extra_params=None):
            
        #print(channel_labels)
        outputs = {}
        extra_outputs = {}
        coarsest_level = len(self.units)
        set_out_scale = set_out_scale if set_out_scale>-1 else coarsest_level
        
        is_list = type(patch_batch) == list
        
        if not is_list:
            channel_stride = patch_batch.shape[1] // coarsest_level
 
    
        #for s in range(set_out_scale,coarsest_level):
        for s in range(min(coarsest_level,set_out_scale+1)):
        #for s in range(set_out_scale):
            
                extra_params_ = extra_params if s == 0 else extra_outputs[s-1]
                outputs[s],extra_outputs[s] = self.step(
                     patch_batch[s] if is_list else patch_batch[:,s*channel_stride:(s+1)*channel_stride,...],
                     A_world[:,s,...].to(device=patch_batch.device),
                     A_p2p.to(device=patch_batch.device),
                     voxel_resolution[s].to(device=patch_batch.device),
                     s,
                     coarsest_level,
                     outputs,
                     padding_mode,
                     channel_map,
                     net_verbosity,
                     extra_params = extra_params_
                     )
        
        return outputs,extra_outputs
    

    @staticmethod
    def merge_results(output_arrays, 
                      vote_arrays,
                      weights = [1],
                      target_array_size = None,
                      mode='bilinear'):
#                      weight_fun = lambda x : torch.sqrt(3+x**2)):
        
            
            nscales = len(output_arrays)
            ref = output_arrays[nscales-1]
            nchannels = ref.shape[0]
            dim = len(ref.shape) - 1 
        
            
            if mode == 'bilinear' and dim == 3:
                mode = 'trilinear'
            
            ref_shape = list(ref.shape[1:])
            
            target_array_size = tls.set_default(target_array_size,ref_shape)
                        
            weights_ = tls.tt(weights) 
            assert(len(weights_)==nscales)
            assert(weights_.amin() >= 0 )
            
            #print(weights)
            result = torch.zeros([1,nchannels] + target_array_size,device=ref.device)
            votes = torch.zeros([1,1] + target_array_size,device=ref.device)
            for scale in range(nscales):
                #print(weights[scale])
                if weights[scale] > 0:
                    result_ = output_arrays[scale][None,...]
                    votes_ = vote_arrays[scale][None,...]
                    
                    if (tls.tt(result.shape)!=tls.tt(result_.shape)).any():
                        result += torch.nn.functional.interpolate(result_*weights[scale],result.shape[2:],mode=mode)
                        votes += torch.nn.functional.interpolate(votes_*weights[scale],votes.shape[2:],mode=mode)
                    else:
                        result += result_*weights[scale]
                        votes += votes_*weights[scale]
                    #.clone()
            vote_mask = votes.repeat([1,result.shape[1],1,1] + ([] if dim == 2 else [1]))
            result[vote_mask>0] /= vote_mask[vote_mask>0]
            
            return result
                          
    @staticmethod
    def merge_results_old(output_arrays, 
                      vote_arrays,
                      weights = [1],
                      target_array_size = None,
                      mode='bilinear',
                      weight_fun = lambda x : torch.sqrt(3+x**2)):
#                      weight_fun = lambda x : torch.sqrt(3+x**2)):
        
            
            nscales = len(output_arrays)
            ref = output_arrays[nscales-1]
            nchannels = ref.shape[0]
            dim = len(ref.shape) - 1 
        
            
            if mode == 'bilinear' and dim == 3:
                mode = 'trilinear'
            
            ref_shape = list(ref.shape[1:])
            
            target_array_size = tls.set_default(target_array_size,ref_shape)
                        
            weights_ = tls.tt(weights) 
            assert(len(weights_)==nscales)
            assert(weights_.amin() >= 0 )
            
            #print(weights)
            result = torch.zeros([1,nchannels] + target_array_size,device=ref.device)
            votes = torch.zeros([1,1] + target_array_size,device=ref.device)
            for scale in range(nscales):
                #print(weights[scale])
                if weights[scale] > 0:
                    result_ = output_arrays[scale][None,...]
                    votes_ = weight_fun(vote_arrays[scale][None,...])
                    
                    if (tls.tt(result.shape)!=tls.tt(result_.shape)).any():
                        result += torch.nn.functional.interpolate(result_*weights[scale],result.shape[2:],mode=mode)
                        votes += torch.nn.functional.interpolate(votes_*weights[scale],votes.shape[2:],mode=mode)
                    else:
                        result += result_*weights[scale]
                        votes += votes_*weights[scale]
                    #.clone()
            vote_mask = votes.repeat([1,result.shape[1],1,1] + ([] if dim == 2 else [1]))
            result[vote_mask>0] /= vote_mask[vote_mask>0]
            
            return result
        
    
    def apply_2_image(self,
                ref_shape,
                ref_affine,
                finest_patch_size_mu,
                coarsest_patch_size_mu,
                dev = "cpu",
                channel_setup = [
                                     {"type":"img","role":"img","src":None,"mode":"bilinear","padding_mode":"zeros","target_channels":[0,1,2]},
                                     {"type":"img","role":"label","src":None,"mode":"nearest","padding_mode":"zeros","target_channels":[3,4,5]},
                                     {"type":"coordinates","system":"torch","target_channels":[6,7]},
                                     {"type":"patch_2_patch","target_channels":[8,9]},
                                     {"type":"valid_mask","target_channels":[10],"ref_id":0},
                                ],
                saliency_map = None,  #{"weights":{"bg":1,"classes":1},"saliency_mapping":lambda x,s : torch.sigmoid(x[:,[0,1,2],...])},
                coordinate_system="world", 
                activation_fun = torch.nn.Identity(),
                patch_size=(32,32),
                num_patches_per_scale = 1,
                num_scales = 1,
                scale_space_mode = pw_settings.default_scale_space_mode,
                repetitions = 1,
                snap = "center",
                augmentation = None,
                net_verbosity=0,
                weights = "uniform",
                scatter_mode = "linear",
                extra_params=None,
                verbosity=0,
                voxel_center_mode=None):

            debug = False
            ch_setup = copy.copy(channel_setup)
            
            src_trafo = ref_affine.to(dev)
            array_size = tls.tt(ref_shape).to(dev)
            dim = array_size.shape[0]
            
            patch_size_t = tls.tt(patch_size,device=dev)
            
            # we do all computations in axis aligned space
            # using physical pixel resolution
            # img_voxel_size = torch.svd(src_trafo[:dim,:dim]).S.abs().flip(dims=(0,))
           # img_voxel_size = torch.norm(src_trafo[:dim,:dim],dim=(0))
           # array_size_mu = array_size * img_voxel_size
            #array_size_mu = tls.mm(array_size.to(torch.float32),src_trafo[:dim,:dim]).abs()
            
            
            assert(dim == len(patch_size))
            assert(ref_affine.shape[0] == len(patch_size)+1)
            assert(ref_affine.shape[1] == len(patch_size)+1)
            
            channel_map, channel_mask, channel_mask_batch, num_channels, valid_mask_id, channel_labels, channel_ids = pch.get_channel_setup(
                          ch_setup,
                          ref_shape,
                          ref_affine,
                          num_scales,
                          dev)      
            
            #print(channel_labels)
            
            patch_size_t_ = patch_size_t.to("cpu").tolist()
            patches = torch.zeros([num_patches_per_scale]+[num_channels]+patch_size_t_,device=dev)
            
            grid = tls.create_grid(patch_size_t,device=dev)
            
            A_world_2_array, A_array_2_torch = pch.world_2_array(ref_shape,src_trafo,dev=dev)
            
            #print("uhh")
            if True: # this one might actually be the correct one for arbitrary cases. TODO: check
                ref_array_size_, ref_array_size_mu_, ref_voxel_size_, ref_affine_ = tls.get_ref_system(array_size,
                                                                                                    src_trafo.clone())
                ref_affine_[-1,:dim] = 0
                array_size_mu = ref_array_size_mu_
                img_voxel_size = ref_voxel_size_
                T_temp_2_world  = tls.mm(torch.inverse(ref_affine_),src_trafo)
            
            else:    
                img_voxel_size = torch.norm(src_trafo[:dim,:dim],dim=(0))
                array_size_mu = array_size * img_voxel_size
                
                T_to_array = torch.eye(dim+1)
                T_to_array[:dim,:dim] = torch.diag(1.0/img_voxel_size)
                T_to_array = T_to_array.to(dev)
                
                T_temp_2_world = tls.mm(T_to_array,src_trafo)
                
            # temporarily map to voxel coordinates, 
            # then to the original affine world space    
            #T_to_array = torch.eye(dim+1)
            #T_to_array[:dim,:dim] = torch.diag(1.0/img_voxel_size)
            #T_to_array = T_to_array.to(dev)
            
            #T_temp_2_world = tls.mm(T_to_array,src_trafo)
            
           
            
            output_arrays = []
            vote_arrays = []
            output_trafos = []
            output_affine = []
            for rep in range(repetitions):
                if verbosity > 0:
                    print("rep {} out of {}".format(rep,repetitions))
              #  A_world_all = []
                A_rel_all = []
                if augmentation is not None:
                    aug_mat,_ = aug.draw_augmentation_mat(augmentation=augmentation,
                                                        n_samples=num_patches_per_scale,
                                                        dim=dim,
                                                        device=dev)
                
                    #print(aug_mat)
                    
                rand_offsets = None
                patch_size_mu = None
               
                T_aug = None
                A = None
                voxel_resolution_all = []
                predictions = None
                outputs = {}
                
                debug_patches = []
                
                coarsest_level = num_scales
                for scale in range(coarsest_level):
                    patch_center_pos = None
                    
                    
                    
                    if saliency_map is not None and scale > 0:
                        if valid_mask_id is None:
                            saliency = predictions
                        else:
                            # we assume the mask is stored in the last channgel
                            assert(channel_mask[valid_mask_id][0]==patches.shape[1]-1)
                            saliency = [predictions,patches[:,None,-1,...]]
                            
                        patch_center_pos = pch.sample_positions_from_saliency_map(
                                             scale,
                                             num_patches_per_scale,
                                             num_channels,
                                             ch_setup,
                                             saliency_map,
                                             channel_mask,
                                             valid_mask_id,
                                             saliency,
                                             noise = False,
                                             mode = "from_patch",
                                             sampling = "inference"
                                             )
                    
                    patch_center_pos = None
                    A, A_rel, rand_offsets, patch_size_mu = pch.sample_coordinates_step(
                                            scale,
                                            array_size_mu, 
                                            img_voxel_size,
                                            A = A,
                                            dev = dev,
                                            patch_size_t=patch_size_t,
                                            snap = snap,
                                            finest_patch_size_mu = finest_patch_size_mu,
                                            coarsest_patch_size_mu = coarsest_patch_size_mu, 
                                            rand_offsets_previous = rand_offsets,
                                            patch_size_mu_prev = patch_size_mu,
                                            num_patches_per_scale = num_patches_per_scale,
                                            num_scales = num_scales,
                                            scale_space_mode = scale_space_mode,
                                            patch_center_pos = patch_center_pos,
                                            T_temp_2_world=T_aug,
                                            voxel_center_mode=voxel_center_mode,
                                            )
                    
                    #  augmentation trafo with respect to patch center
                    if augmentation is not None:
                        if scale == 0:
                                T_center = rand_offsets.clone() 
                                T_center[:,-1,:dim] += patch_size_mu/2.0
                            
                                T_aug = tls.mm(torch.inverse(T_center),aug_mat)
                                T_aug = tls.mm(T_aug,T_center)
                    else:
                        T_aug = torch.eye(dim+1).to(device=dev)
                        
                    A_aug = tls.mm(A,T_aug)
                    
                    
                    A_world = tls.mm(A_aug,T_temp_2_world)
                    
                    # all matrices map from [0..1] to either world, 
                    # array or rel torch image coordinates
                    A_array = tls.mm(A_world,A_world_2_array)
                    A_torch = tls.mm(A_array,A_array_2_torch)
                    
                    channel_offset = 0
                    
                    #voxel_resolution = patch_size_mu / patch_size_t
                    if tls.PW_NEW_ARRAY_MAP:
                        voxel_resolution = patch_size_mu / (patch_size_t-1)
                    else:
                        voxel_resolution = patch_size_mu / patch_size_t
                    
                    
                    voxel_resolution_all += [voxel_resolution]
                    
                 
                    
                    # collect requested patches
                    pch.print_patches(
                                    ch_setup,
                                    channel_offset,
                                    channel_mask,
                                    patches,
                                    grid,
                                    A_world,
                                    A_array,
                                    A_torch,
                                    A_rel,
                                    voxel_resolution)
                    
                    #print(patches.device)
                    
                    if debug:
                        debug_patches += [patches.clone()]
                    
                    
                    if False:
                    #if scale > 0 and debug:
                        grid_p2p = tls.mm_(grid,A_rel)
                        tmp2 = torch.nn.functional.grid_sample( 
                            debug_patches[scale-1],
                            grid_p2p,#patch_batch.patchlist[f2-1].grid.to(device=outputs[str(f2)].device), 
                            mode=self.grid_crop, 
                            padding_mode="zeros",
                            align_corners=True)
                        plt.imshow(torch.cat([tmp2[0,0,...],debug_patches[scale][0,0,...]],dim=1))
                        plt.show()

                    A_rel_all += [A_rel[:,None,...]]
                    
                   
                    
                    input_channel_map = tls.tt([channel_map[a] for a in range(len(channel_map))])
                        
                    outputs[scale],extra_params_ = self.step(
                             patches[:,:-1,...] if valid_mask_id else patches,
                             A_world_t=A_world,#torch.cat(A_world_all,dim=1),
                             A_p2p=torch.cat(A_rel_all,dim=1),
                             voxel_resolution=voxel_resolution,
                             s=scale,
                             coarsest_level=coarsest_level,
                             outputs=outputs,
                             padding_mode=pw_settings.default_patch_forwarding_padding_mode,
                             channel_map = input_channel_map[:-1] if valid_mask_id else input_channel_map,
                             net_verbosity=net_verbosity,
                             extra_params=extra_params if scale == 0 else extra_params_
                             )
                    
                    
                    predictions = outputs[scale].clone()
                    #print(predictions.amax())
                     
                    if False:
                    #if scale == 1 and debug:
                        plt.imshow(torch.cat((predictions[0,0,...],predictions[0,3,...]),dim=1))
                        plt.show()
                        blu = 1
                   
                    # initialize output arrays
                    if len(output_arrays)<scale+1:
                        #print(array_size_mu)
                        #print(img_voxel_size)
                        #print(voxel_resolution)
                        # we avoid a better resolution than defined by img_voxel_size
                        #best_shape_ = array_size_mu / torch.maximum(voxel_resolution,img_voxel_size)

                        if tls.PW_NEW_ARRAY_MAP:
                            best_shape_ = array_size_mu / torch.maximum(voxel_resolution,img_voxel_size) + 1
                        else:
                            best_shape_ = array_size_mu / torch.maximum(voxel_resolution,img_voxel_size)
                        
                        best_shape = torch.round(best_shape_).to(dtype=torch.int).tolist()
                        out_channels = predictions.shape[1]
                        out_shape = [out_channels] + best_shape
                        output_arrays += [torch.zeros(out_shape,device=dev)]
                        out_v_shape = [1] + best_shape
                        vote_arrays += [torch.zeros(out_v_shape,device=dev)]
                        
                        #out_scale_fact = torch.eye(dim+1)
                        #out_scale_fact[:dim,:dim] = torch.diag(array_size / best_shape_)
                        #ref_affine_ = tls.mm(ref_affine,out_scale_fact)
                        
                        out_scale_fact = torch.eye(dim)
                        out_scale_fact = torch.diag(array_size / best_shape_)
                        ref_affine_ = ref_affine.clone()
                        ref_affine_[:dim,:dim] = tls.mm(src_trafo[:dim,:dim],out_scale_fact)
                        A_world_2_array_, _ = pch.world_2_array(best_shape,ref_affine_,dev=dev)
                        
                        output_trafos += [A_world_2_array_]
                        output_affine += [ref_affine_]
                        #output_accumulators
                    
                    A_2_array = tls.mm(A_world,output_trafos[scale])
                    
                    grid_array = tls.mm_(grid,A_2_array)
                    pch.scatter_patches(patch_batch = activation_fun(predictions),
                                    target_img = output_arrays[scale],
                                    accumulator = vote_arrays[scale],
                                    grid_array = grid_array,
                                    weights=weights,
                                    mode=scatter_mode)
                                    #A_2_array = A_2_array)    
                       
                    if debug:
                        self.debug_patches = debug_patches
            return output_arrays, vote_arrays, output_affine
            
            
        
    
    def apply_2_image_inc(self,
                ref_shape,
                ref_affine,
                finest_patch_size_mu,
                coarsest_patch_size_mu,
                scale,
                dev = "cpu",
                channel_setup = [
                                     {"type":"img","role":"img","src":None,"mode":"bilinear","padding_mode":"zeros","target_channels":[0,1,2]},
                                     {"type":"img","role":"label","src":None,"mode":"nearest","padding_mode":"zeros","target_channels":[3,4,5]},
                                     {"type":"img","role":"ins_feats","src":None,"mode":"bilinear","padding_mode":"border","target_channels":[6,7,8]},
                                     {"type":"valid_mask","target_channels":[9],"ref_id":0},
                                ],
                saliency_map = None,  #{"src_id":1,"channels":[0,1,2],"weights":{"bg":1,"classes":1}},
                coordinate_system="world", 
                activation_fun = torch.nn.Identity(),
                patch_size=(32,32),
                num_patches_per_scale = 1,
                num_scales = 1,
                scale_space_mode = pw_settings.default_scale_space_mode,
                repetitions = 1,
                snap = "center",
                augmentation = None,
                net_verbosity=0,
                weights = "uniform",
                scatter_mode = "linear",
                sampling = "training",
                extra_params=None,
                #
                output_array = None,
                vote_array = None,
                output_trafo = None,
                output_affine = None,                
                verbosity=0,
                voxel_center_mode=None,
                grid_mode = None,
                grid_mode_runs = 1,
                debug = False):


            
            
            ch_setup = copy.copy(channel_setup)
            
            src_trafo = ref_affine.to(dev)
            array_size = tls.tt(ref_shape).to(dev)
            dim = array_size.shape[0]
            
            patch_size_t = tls.tt(patch_size,device=dev)
            
            assert(dim == len(patch_size))
            assert(ref_affine.shape[0] == len(patch_size)+1)
            assert(ref_affine.shape[1] == len(patch_size)+1)
            
            channel_map, channel_mask, channel_mask_batch, num_channels, valid_mask_id, channel_labels, channel_ids = pch.get_channel_setup(
                          ch_setup,
                          ref_shape,
                          ref_affine,
                          num_scales,
                          dev)      
            
            patch_size_t_ = patch_size_t.to("cpu").tolist()
            patches = torch.zeros([num_patches_per_scale]+[num_channels]+patch_size_t_,device=dev)
            
            grid = tls.create_grid(patch_size_t,device=dev)
            
            A_world_2_array, A_array_2_torch = pch.world_2_array(ref_shape,src_trafo,dev=dev)
            
            if True: # this one might actually be the correct one for arbitrary cases. TODO: check
                ref_array_size_, ref_array_size_mu_, ref_voxel_size_, ref_affine_ = tls.get_ref_system(array_size,
                                                                                                    src_trafo.clone())
                ref_affine_[-1,:dim] = 0
                array_size_mu = ref_array_size_mu_
                img_voxel_size = ref_voxel_size_
                T_temp_2_world  = tls.mm(torch.inverse(ref_affine_),src_trafo)
            
            else:    
                img_voxel_size = torch.norm(src_trafo[:dim,:dim],dim=(0))
                array_size_mu = array_size * img_voxel_size
                
                T_to_array = torch.eye(dim+1)
                T_to_array[:dim,:dim] = torch.diag(1.0/img_voxel_size)
                T_to_array = T_to_array.to(dev)
                
                T_temp_2_world = tls.mm(T_to_array,src_trafo)
                
            
            #output_arrays = []
            #vote_arrays = []
            #output_trafos = []
            #output_affine = []
            
            if grid_mode is not None:
               patch_sizes_mu = pch.get_patch_sizes(finest_patch_size_mu.cpu(),
                   coarsest_patch_size_mu.cpu(),
                   scale_space_mode,
                   num_scales)
               overlap = grid_mode

              # print("patch_sizes_mu: ",patch_sizes_mu)
               #print("scale: ",scale)
               ref_array_size_mu_cpu = ref_array_size_mu_.cpu()
               current_patch_size = patch_sizes_mu[scale] * (1-overlap)
              # print("current_patch_size: ",current_patch_size)
                
               n_patches = torch.ceil(ref_array_size_mu_cpu/ current_patch_size)
               #print(n_patches)
               n_patches_i = n_patches.to(torch.int)
               #print(n_patches_i)
               if dim == 2:
                   patch_grid = tls.create_grid(n_patches_i)*(n_patches[None,None,:]-1)
               else:
                   patch_grid = tls.create_grid(n_patches_i)*(n_patches[None,None,None,:]-1)
               all_patch_center_pos = patch_grid.reshape([n_patches_i.prod(),dim]) * current_patch_size[None,:] + current_patch_size[None,:]/2
               
               if grid_mode_runs > 1:
                   all_patch_center_pos_ = all_patch_center_pos.clone()
                   for r in range(grid_mode_runs-1):
                       all_patch_center_pos = torch.cat([all_patch_center_pos_+(-0.5+torch.rand_like(all_patch_center_pos_))*current_patch_size[None,:],
                                                        all_patch_center_pos],
                                                        dim=0)
               
               all_patch_center_pos /= ref_array_size_mu_cpu
               all_patch_center_pos = all_patch_center_pos.to(device=dev)
               grid_patches_pos_start = 0
               grid_patches_pos_total = all_patch_center_pos.shape[0]
               
               repetitions = int(math.ceil(grid_patches_pos_total/num_patches_per_scale))
               #print("scale ",scale)
               #print("overriding repetitions to ",repetitions)
               #print("grid_patches_pos_total : ",grid_patches_pos_total)
               
            
           # print("")
           
            #print("WTF ######")
            #print("repetitions :",repetitions)
            #print("num_patches_per_scale :",num_patches_per_scale)
            #if scale == 8:
            #    repetitions = 1
            
            for rep in range(repetitions):

                patch_center_pos = None
                if saliency_map is not None:
                    patch_center_pos = pch.sample_positions_from_saliency_map(
                                        scale,
                                        num_patches_per_scale,
                                        num_channels,
                                        ch_setup,
                                        saliency_map,
                                        channel_mask,
                                        valid_mask_id,
                                        noise = True,
                                        mode = "from_img",
                                        sampling=sampling,
                                        trafos = {"T_temp_2_world":T_temp_2_world,
                                                "array_size_mu":array_size_mu,
                                                }
                                        )
                
                    
                if grid_mode is not None:
                    assert(saliency_map is None)
                   # print("grid_patches_pos_start :",grid_patches_pos_start)
                  #  print("grid_patches_pos_total :",grid_patches_pos_total)
                    
                    #grid_patches_pos_total-grid_patches_pos_start
                    
                    draw_grid_patches = min(num_patches_per_scale,
                                                      grid_patches_pos_total-grid_patches_pos_start
                                                      )
                    if draw_grid_patches != num_patches_per_scale:
                      #  print("updating num_patches_per_scale ",num_patches_per_scale," to ",draw_grid_patches)
                        num_patches_per_scale = draw_grid_patches
                        patches = torch.zeros([num_patches_per_scale]+[num_channels]+patch_size_t_,device=dev)
                        
                        
                    patch_center_pos = all_patch_center_pos[grid_patches_pos_start:grid_patches_pos_start+draw_grid_patches,:]
                    grid_patches_pos_start = grid_patches_pos_start+draw_grid_patches
                    

                if verbosity > 0:
                    print("rep {} out of {}".format(rep,repetitions))
              #  A_world_all = []
             #   A_rel_all = []
                if augmentation is not None:
                    aug_mat,_ = aug.draw_augmentation_mat(augmentation=augmentation,
                                                        n_samples=num_patches_per_scale,
                                                        dim=dim,
                                                        device=dev)
                
                rand_offsets = None
                patch_size_mu = None
               
                T_aug = None
                A = None
               # voxel_resolution_all = []
                predictions = None
                #outputs = {}
                
                debug_patches = []
                debug_output_patches = []
                
                coarsest_level = num_scales
                
                if True:
                #for scale in range(coarsest_level):
                    #patch_center_pos = None
                    
                    A, A_rel, rand_offsets, patch_size_mu = pch.sample_coordinates_step(
                                            scale,
                                            array_size_mu,
                                            img_voxel_size,
                                            A = A,#will be None in this case all the time
                                            dev = dev,
                                            patch_size_t=patch_size_t,
                                            snap = snap,
                                            finest_patch_size_mu = finest_patch_size_mu,
                                            coarsest_patch_size_mu = coarsest_patch_size_mu, 
                                            rand_offsets_previous = rand_offsets,
                                            patch_size_mu_prev = patch_size_mu,#will be None in this case all the time
                                            num_patches_per_scale = num_patches_per_scale,
                                            num_scales = num_scales,
                                            scale_space_mode = scale_space_mode,
                                            patch_center_pos = patch_center_pos,
                                            T_temp_2_world=T_aug,#will be None in this case all the time
                                            sample_as_parent_patch = True,
                                            voxel_center_mode=voxel_center_mode,
                                            )
                    
                    #  augmentation trafo with respect to patch center
                    if augmentation is not None:
                        #if scale == 0:
                            T_center = rand_offsets.clone() 
                            T_center[:,-1,:dim] += patch_size_mu/2.0
                        
                            T_aug = tls.mm(torch.inverse(T_center),aug_mat)
                            T_aug = tls.mm(T_aug,T_center)
                    else:
                        T_aug = torch.eye(dim+1).to(device=dev)
                        
                    A_aug = tls.mm(A,T_aug)
                    
                    A_world = tls.mm(A_aug,T_temp_2_world)
                    
                    # all matrices map from [0..1] to either world, 
                    # array or rel torch image coordinates
                    A_array = tls.mm(A_world,A_world_2_array)
                    A_torch = tls.mm(A_array,A_array_2_torch)
                    
                    channel_offset = 0
                    
                    #voxel_resolution = patch_size_mu / patch_size_t
                    if tls.PW_NEW_ARRAY_MAP:
                        voxel_resolution = patch_size_mu / (patch_size_t-1)
                    else:
                        voxel_resolution = patch_size_mu / patch_size_t
                        
                    #print("voxel_resolution ",voxel_resolution)
                    
                    #voxel_resolution_all += [voxel_resolution]
                    
                    # collect requested patches
                    pch.print_patches(
                                    ch_setup,
                                    channel_offset,
                                    channel_mask,
                                    patches,
                                    grid,
                                    A_world,
                                    A_array,
                                    A_torch,
                                    A_rel,
                                    voxel_resolution)
                    
                    #print(patches.device)
                    
                    if debug:
                        debug_patches += [patches.clone()]
                    
                    
                    
                    input_channel_map = tls.tt([channel_map[a] for a in range(len(channel_map))])
                        
                    outputs,extra_params = self.step(
                             patches[:,:-1,...] if valid_mask_id else patches,
                             A_world_t=A_world,#torch.cat(A_world_all,dim=1),
                             #A_p2p=torch.cat(A_rel_all,dim=1),
                             A_p2p=None,
                             voxel_resolution=voxel_resolution,
                             s=scale,
                             coarsest_level=coarsest_level,
                             outputs = None,
                           #  outputs=outputs,
                             padding_mode=pw_settings.default_patch_forwarding_padding_mode,
                             channel_map = input_channel_map[:-1] if valid_mask_id else input_channel_map,
                             net_verbosity=net_verbosity,
                             extra_params=extra_params#, if scale == 0 else extra_params_
                             )
                    
                    if debug:
                        debug_output_patches += [outputs.clone()]
                    
                    
                    predictions = outputs.clone()
                 
                   
                    # initialize output arrays
                    if output_array is None:
                    #if len(output_arrays)<scale+1:
                        # we avoid a better resolution than defined by img_voxel_size
                        #best_shape_ = array_size_mu / torch.maximum(voxel_resolution,img_voxel_size)
                        if tls.PW_NEW_ARRAY_MAP:
                            best_shape_ = array_size_mu / torch.maximum(voxel_resolution,img_voxel_size) + 1
                        else:
                            best_shape_ = array_size_mu / torch.maximum(voxel_resolution,img_voxel_size)
                            
                       # print("best_shape_:",best_shape_)
                       # print("array_size_mu:",array_size_mu)
                       # print("voxel_resolution:",voxel_resolution)
                       # print("img_voxel_size:",img_voxel_size)

                        
                        best_shape = torch.round(best_shape_).to(dtype=torch.int).tolist()
                        out_channels = predictions.shape[1]
                        out_shape = [out_channels] + best_shape
                        output_array = torch.zeros(out_shape,device=dev)
                        out_v_shape = [1] + best_shape
                        vote_array = torch.zeros(out_v_shape,device=dev)
                        
                        out_scale_fact = torch.eye(dim)
                        out_scale_fact = torch.diag(array_size / best_shape_)
                        ref_affine_ = ref_affine.clone()
                        ref_affine_[:dim,:dim] = tls.mm(src_trafo[:dim,:dim],out_scale_fact)
                        A_world_2_array_, _ = pch.world_2_array(best_shape,ref_affine_,dev=dev)
                        
                        output_trafo = A_world_2_array_
                        output_affine = ref_affine_
                    
                    #print(output_trafo)
                    #print(A_world)
                    A_2_array = tls.mm(A_world,output_trafo)
                    
                    grid_array = tls.mm_(grid,A_2_array)
                    
                    
                    #debug_data = {}
                    #debug_data["patch_batch"] = activation_fun(predictions).cpu().clone()
                    #debug_data["target_img"] = output_array.cpu().clone()
                    #debug_data["accumulator"] = vote_array.cpu().clone()
                    #debug_data["grid_array"] = grid_array.cpu().clone()
                    #debug_data["weights"] = weights#.cpu()
                    #debug_data["mode"] = scatter_mode#.cpu()
                    #torch.save(debug_data,"/home/skibbe/projects/dpw/wtf/wtf"+str(scale)+".tar")
                    #scale
                    pch.scatter_patches(patch_batch = activation_fun(predictions),
                                    target_img = output_array,
                                    accumulator = vote_array,
                                    grid_array = grid_array,
                                    weights=weights,
                                    mode=scatter_mode)
                                    #A_2_array = A_2_array)    
                       
                    if debug:
                        self.debug_patches = debug_patches
                        self.debug_output_patches = debug_output_patches
            return output_array, vote_array, output_affine, extra_params
    
                
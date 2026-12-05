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
#from .networks import simple_ND_UNET,simple_ND_Encoder,simple_ND_Regnet,Fourier_Net,affine_reg_net,affine_reg_net_simple,affine_reg_net_4x4
import torch.nn.functional as F
import matplotlib.pyplot as plt
#from monai.networks.blocks import DVF2DDF
#from monai.networks.nets import RegUNet,LocalNet,GlobalNet
import pw.registration_training as regt
import pw.registration_helper as regh


def compute_ref_center(center,bb,align_bb):
    reference_center = center.clone()
    for item in align_bb:
        dim = item[0]
        side = item[1]
        if side == -1:
            reference_center[dim] = bb[0,0,0,0,dim]
        elif side == 1:
            reference_center[dim] = bb[0,0,0,1,dim]
    return reference_center

def compute_warp_field_simple(
             dev,
             my_model,
             img_Target,
             img_Move,
             best_res,
             patch_size,
             finest_patch_size_mu,
             coarsest_patch_size_mu,
             scale_space_mode,
             scale_space_method,
             interpolation,
             augmentation,
             patch_augmentation,
             normalize_inputs,
             multiscale_element_sizes = None,
             voxel_center_mode = None,
             num_patches_per_scale = 50,
             oversampling = 20,
             define_scales = None,
             stop_scale = None,
             img_D = None,
             verbose = True,
             post_mat = None,
             align ="center_of_image",
             min_patches_per_scale = 25,#min_num_repetitions_per_scale = 10,
            saliency_weights={"bg":1,"classes":4},
            no_saliency = False,
             snap = "valid",
             scatter_mode="linear",
             weights = "cosine",
            grid_mode = None,
            grid_mode_runs = 1,
            grid_skip_scales = [],
            ref_scale = 1,
            accu_snapshot = False,
            align_bb=[],
            reslice_device="cpu"):    

                 
    
    #dev = my_model.device
    dim = 3
    assert(align in ["center_of_image","center_of_mass"])
    
    img_T = pch.pw_img(img_Target.tensor.to(device=dev),
                       img_Target.affine.to(dev),
                       scale_space_method,
                       crop_margins=False,
                       multiscale_element_sizes=multiscale_element_sizes,
                       voxel_center_mode=voxel_center_mode)
    
    
    if  align == "center_of_mass":
        img_T.compute_COM()
        reference_center = compute_ref_center(img_T.COM,img_T.bb,align_bb)
        img_M = pch.pw_img(img_Move.tensor.to(device=dev),
                           img_Move.affine.to(dev),
                           scale_space_method,
                           align="center_of_mass",
                           reference_center=reference_center,
                           multiscale_element_sizes=multiscale_element_sizes,
                           voxel_center_mode=voxel_center_mode)
    else:
        reference_center = compute_ref_center(img_T.center,img_T.bb,align_bb)    
        img_M = pch.pw_img(img_Move.tensor.to(device=dev),
                           img_Move.affine.to(dev),
                           scale_space_method,
                           align="center_of_image",
                           reference_center=reference_center,
                           multiscale_element_sizes=multiscale_element_sizes,
                           voxel_center_mode=voxel_center_mode)

   # verbose = True
    #print(img_T.offset)
    #print(img_T.center)
    #print(img_T.tensor.shape)
    #print(img_M.offset)
    #print(img_M.center)
    #print(img_M.tensor.shape)

    num_input_channels = img_Target.tensor.shape[0]

    num_scales = len(my_model.units)
    num_scales_ = num_scales 

    if stop_scale is not None:
        num_scales = min(stop_scale+1,num_scales)
#        assert(num_scales<=len(my_model.units))
        
    
    start_t = time.time()

    patchwork_time = 0
        
    
    
    ref_voxel_size = best_res*ref_scale
    world_array_size, world_array_size_mu, img_voxel_size, world_affine = tls.get_ref_system(
        img_T.array_size.clone(),
        img_T.affine.clone(),
        re_center=False,
        ref_voxel_size=ref_voxel_size)
    ref_shape = world_array_size
    ref_affine = world_affine
    
    def apply(scale,channel_setup,
              repetitions,
              num_patches_per_scale_,
              finest_patch_size_mu,
              coarsest_patch_size_mu,
              grid_mode,
              saliency_map,
              ):
        output_array, vote_array, output_affine,extra_params = my_model.apply_2_image_inc(
            ref_shape,
            ref_affine,
            finest_patch_size_mu,
            coarsest_patch_size_mu,
            scale,
            dev = dev,
            channel_setup = channel_setup,  
                saliency_map = saliency_map,# {"src_id":0,"channels":[0],"weights":saliency_weights} if (grid_mode is None and not no_saliency) else None,
            coordinate_system="world", 
            activation_fun = torch.nn.Identity(),
            patch_size=patch_size,
            num_patches_per_scale = num_patches_per_scale_,
            num_scales = num_scales_,
            repetitions = repetitions,
            weights = weights,
            scatter_mode = scatter_mode,
            scale_space_mode = scale_space_mode,
            snap = snap,
            augmentation = augmentation,
            extra_params={"moving_imgs":[img_M],
                          "padding_mode":"zeros",
                          "mode":interpolation,
                          "normalize_inputs":normalize_inputs,
                          "patch_augmentation":patch_augmentation,
                          "post_mat":post_mat},
            voxel_center_mode=voxel_center_mode,
            grid_mode=grid_mode,
            grid_mode_runs=grid_mode_runs,
            )
        return output_array, vote_array, output_affine
    
   # verbose = True
    base_list = torch.arange(num_input_channels)
    coordinate_list = torch.arange(3)
                 
    Delta = None
    if img_D is None:
        channel_setup = [
                             {"type":"img","role":"img","src":img_T,"mode":interpolation,"padding_mode":"zeros","target_channels":base_list.tolist()},
                             {"type":"coord","system":"world","target_channels":(coordinate_list+num_input_channels).tolist()},
                             {"type":"valid_mask","target_channels":[num_input_channels+3],"ref_id":0},
                        ] 
        
    else:
        channel_setup = [
                            {"type":"img","role":"img","src":img_T,"mode":interpolation,"padding_mode":"zeros","target_channels":base_list.tolist()},
                            {"type":"img","role":"delta","src":img_D,"mode":interpolation,"padding_mode":"border","target_channels":(coordinate_list+num_input_channels).tolist()},
                            {"type":"coord","system":"world","target_channels":(coordinate_list+num_input_channels+3).tolist()},
                            {"type":"valid_mask","target_channels":[num_input_channels+3*2],"ref_id":0},
                    ]
        Delta = img_D.tensor[None,...]    

    if verbose:
        print(channel_setup)

    my_model.eval()


    scales = range(num_scales)
    
    if define_scales is not None:
        scales = define_scales 
    
   # scales = [0,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2]
    if verbose:
        print("scales: {}".format(scales))
    
    if num_scales > 1:
        s_alphas = tls.tt(scales)/(num_scales-1)
    else:
        s_alphas = tls.tt(scales)
        
    patch_sizes = (finest_patch_size_mu[None,:].cpu()*(s_alphas[:,None])+coarsest_patch_size_mu[None,:].cpu()*(1-s_alphas[:,None]))
    patch_volumes = patch_sizes.prod(dim=1)
    oversampling = oversampling
    patch_drawing_factor = oversampling*(world_array_size_mu.cpu().prod()/patch_volumes)

    
    with torch.no_grad():
        for scale_i, scale in enumerate(scales):
    
            start_patch_t = time.time()
            if verbose:
                print("{} / {} ({})".format(scale_i,len(scales)-1,scale))
            
            if verbose:
                print("patch drawing factor: {}".format(patch_drawing_factor[scale_i]))
                
                
            #repetitions = max(int((patch_drawing_factor[scale_i] / num_patches_per_scale).ceil().item()),min_num_repetitions_per_scale)
            
            num_patches_per_scale_ = num_patches_per_scale
            repetitions = max(int((patch_drawing_factor[scale_i] / num_patches_per_scale).ceil().item()),1)            
            if repetitions == 1:
                num_patches_per_scale_ = max(int(patch_drawing_factor[scale_i].item()),min_patches_per_scale)
                
                
            #num_patches_per_scale_  = int(num_patches_per_scale * math.ceil(num_patches_per_scale_ / num_patches_per_scale) )
            #min_patches
            #repetitions = max(int((patch_drawing_factor[scale_i] / num_patches_per_scale).ceil().item()),1)
            if verbose:
                print("repetitions: {}".format(repetitions))
            
#            if repetitions == 1:
#                patch_drawing_factor[scale_i]
            
            #repetitions = 1
            
            
            grid_mode_scale = grid_mode if scale not in grid_skip_scales else None
            
            saliency_map = {"src_id":0,"channels":[0],"weights":saliency_weights} if (grid_mode_scale is None and not no_saliency) else None
            
            if verbose:
                print("scale {} grid_mode_scale {}".format(scale,grid_mode_scale))
            
            output_array, vote_array, output_affine = apply(scale,channel_setup,
                                                            repetitions,
                                                            num_patches_per_scale_,
                                                            finest_patch_size_mu,
                                                            coarsest_patch_size_mu,
                                                            grid_mode = grid_mode_scale,
                                                            saliency_map = saliency_map)
        
            delta = pw.merge_results([output_array],[vote_array],weights = [1])[:,:dim,...]    

            if False:
                debug_data = {}
                debug_data["delta"] = delta.cpu().clone()
                debug_data["vote_array"] = vote_array.cpu().clone()
                debug_data["output_array"] = output_array.cpu().clone()
                torch.save(debug_data,"/home/skibbe/projects/dpw/wtf/wtf"+str(scale)+".tar")

            if verbose:
                print("delta shape",delta.shape)
                print("img_T shape",img_T.tensor.shape)
                print("img_M shape",img_M.tensor.shape)
    
            patchwork_time += time.time() - start_patch_t
            
    
            accu_media = vote_array[-1].median()
            if verbose:
                print("accu median:",accu_media)
        
        
            
            
            
            delta = torch.nn.functional.interpolate(delta, size=ref_shape.cpu().tolist(), mode='trilinear', align_corners=True)
           
            if verbose:
                print("{} {} {}".format(delta.amin(),delta.abs().mean(),delta.amax()))
            
            Delta = delta.clone() if Delta is None else Delta + delta
            
            #patch_M, coordinates_M, grid_torch_moved, grid_array_moved
            
            patch_M, coordinates_M, _ , _ = regh.plot_result_simple(Delta,
                                                                    img_M,
                                                                    img_T,
                                                                    ref_affine,
                                                                    ref_shape)
        
    
            img_D = pch.pw_img(Delta[0,...],ref_affine.to(dev),"none")
            
            channel_setup = [
                                 {"type":"img","role":"img","src":img_T,"mode":interpolation,"padding_mode":"zeros","target_channels":base_list.tolist()},
                                 {"type":"img","role":"delta","src":img_D,"mode":interpolation,"padding_mode":"border","target_channels":(coordinate_list+num_input_channels).tolist()},
                                 {"type":"coord","system":"world","target_channels":(coordinate_list+num_input_channels+3).tolist()},
                                 {"type":"valid_mask","target_channels":[num_input_channels+2*3],"ref_id":0},
                            ]

   
        

       # reslice_device = "cpu"

        
        if reslice_device != img_Target.tensor.device:
            img_O = pch.pw_img(img_Target.tensor.to(device=reslice_device),img_Target.affine.to(device=reslice_device))
            img_O_M = pch.pw_img(img_Move.tensor.to(device=reslice_device),img_Move.affine.to(device=reslice_device))
        else:
            img_O = img_Target
            img_O_M = img_Move

        delta = Delta.to(device=reslice_device)

        
        ref_shape_ = ref_shape.to(device=reslice_device)
        ref_affine_ = ref_affine.to(device=reslice_device)
        ref_world_2_array, ref_array_2_torch = pch.world_2_array(ref_shape_,ref_affine_,dev=reslice_device)
        ref_array_2_world = ref_world_2_array.inverse()
        
        if tls.PW_NEW_ARRAY_MAP:
            grid_ = tls.create_grid(ref_shape_,device=reslice_device)*(ref_shape_[None,None,None,:]-1)
        else:
            grid_ = tls.create_grid(ref_shape_,device=reslice_device)*(ref_shape_[None,None,None,:])
        
        coordinates_T = tls.mm_At_l2c(grid_[None,...],ref_array_2_world)
        
        coordinates_M = coordinates_T + delta
        
        interp_mat = tls.mm(img_O.affine,torch.inverse(ref_affine_))
        T = pch.map_2_torch(ref_shape_-1)#.to(reslice_device)
        interp_mat = tls.mm(interp_mat,T)
        
        grid = tls.create_grid(img_O.array_size,device=reslice_device)*(img_O.array_size[None,None,None,:]-1)
        
        
        
        grid_torch = tls.mm_At_l2l(grid,interp_mat)
        
        
        #coordinates_M_ = torch.nn.functional.interpolate(coordinates_M, size=(1.1*ref_shape).cpu().tolist(), mode='trilinear', align_corners=True)
        #coordinates_M_org = pch.gather_patches(coordinates_M_[0,...],grid_torch)
        coordinates_M_org = pch.gather_patches(coordinates_M[0,...],grid_torch)
        
        src_img = img_O_M
        undo_offset = torch.eye(4).to(reslice_device)
        undo_offset[-1,:3] = img_M.offset
        src_affine = tls.mm(src_img.affine,undo_offset)
        src_world_2_array, src_array_2_torch = pch.world_2_array(src_img.array_size,src_affine,dev=reslice_device)
        
        
        src_world_2_torch = tls.mm(src_world_2_array,src_array_2_torch)
        A_w2t_M = src_world_2_torch
        A_w2a_M = src_world_2_array
        A_a2t_M = src_array_2_torch
        
        #coordinates_M_org_torch = tls.mm_At_c2l(coordinates_M_org,w2t_M)
        
        end_t = time.time()
        
        last_accu  = None
        if accu_snapshot:
            print(coordinates_M.shape)
            print(vote_array.shape)
            last_accu = pch.gather_patches(vote_array.cpu(),grid_torch.cpu())[0,...]
            
        
        return coordinates_M_org, A_w2a_M, A_w2t_M, A_a2t_M, img_D, coordinates_M, end_t - start_t,last_accu 






def compute_warp_field(
             dev,
             my_model,
             img_Target,
             img_Move,
             best_res,
             patch_size,
             finest_patch_size_mu,
             coarsest_patch_size_mu,
             scale_space_mode,
             scale_space_method,
             interpolation,
             augmentation,
             patch_augmentation,
             normalize_inputs,
             multiscale_element_sizes = None,
             voxel_center_mode = None,
             num_patches_per_scale = 50,
             repetitions_ = 100,
             oversampling = 20,
             stop_scale = None,
             patch_stream = False,
             img_D = None,
             verbose = True,
             post_mat = None,
             min_num_patches_per_scale = 10,
            saliency_weights={"bg":1,"classes":4},
             snap = "valid",
             scatter_mode="linear",
             weights = "cosine",
            grid_mode = None,
            align_bb=[]):    

                 
    
    #dev = my_model.device
    dim = 3
    
    
    img_T = pch.pw_img(img_Target.tensor.to(device=dev),
                       img_Target.affine.to(dev),
                       scale_space_method,
                       crop_margins=False,
                       multiscale_element_sizes=multiscale_element_sizes,
                       voxel_center_mode=voxel_center_mode)
    
    
    reference_center = compute_ref_center(img_T.center,img_T.bb,align_bb)
    
                
    img_M = pch.pw_img(img_Move.tensor.to(device=dev),
                       img_Move.affine.to(dev),
                       scale_space_method,
                       align="center_of_image",
                       reference_center=reference_center,
                       multiscale_element_sizes=multiscale_element_sizes,
                       voxel_center_mode=voxel_center_mode)

    #print(img_T.offset)
    #print(img_T.center)
    #print(img_T.tensor.shape)
    #print(img_M.offset)
    #print(img_M.center)
    #print(img_M.tensor.shape)

    num_input_channels = img_Target.tensor.shape[0]

    num_scales = len(my_model.units)
    num_scales_ = num_scales 

    if stop_scale is not None:
        num_scales = min(stop_scale+1,num_scales)
#        assert(num_scales<=len(my_model.units))
        
    
    start_t = time.time()

    patchwork_time = 0
        
    
    ref_scale = 1
    ref_voxel_size = best_res*ref_scale
    world_array_size, world_array_size_mu, img_voxel_size, world_affine = tls.get_ref_system(
        img_T.array_size.clone(),
        img_T.affine.clone(),
        re_center=False,
        ref_voxel_size=ref_voxel_size)
    ref_shape = world_array_size
    ref_affine = world_affine
    
    def apply(scale,channel_setup,repetitions,
              finest_patch_size_mu,
              coarsest_patch_size_mu):
        output_array, vote_array, output_affine,extra_params = my_model.apply_2_image_inc(
            ref_shape,
            ref_affine,
            finest_patch_size_mu,
            coarsest_patch_size_mu,
            scale,
            dev = dev,
            channel_setup = channel_setup,  
                saliency_map = {"src_id":0,"channels":[0],"weights":saliency_weights} if grid_mode is None else None,
            coordinate_system="world", 
            activation_fun = torch.nn.Identity(),
            patch_size=patch_size,
            num_patches_per_scale = num_patches_per_scale,
            num_scales = num_scales_,
            repetitions = repetitions,
            #snap = "center",
            weights = weights,
            #weights = "pyramid",
            scatter_mode = scatter_mode,
            scale_space_mode = scale_space_mode,
            #scatter_mode = "nearest",
            #weights = "uniform",
            snap = snap,
            augmentation = augmentation,
            extra_params={"moving_imgs":[img_M],
                          "padding_mode":"zeros",
                          "mode":interpolation,
                          "normalize_inputs":normalize_inputs,
                          "patch_augmentation":patch_augmentation,
                          "post_mat":post_mat},
            voxel_center_mode=voxel_center_mode,
            grid_mode=grid_mode,
            )
        return output_array, vote_array, output_affine
    
    
    
    def apply_stream(scale,channel_setup,repetitions,
              finest_patch_size_mu,
              coarsest_patch_size_mu):
        output_array, vote_array, output_affine = my_model.apply_2_image(
            ref_shape,
            ref_affine,
            finest_patch_size_mu,
            coarsest_patch_size_mu,
            dev = dev,#"cuda",
            channel_setup = channel_setup,  
            saliency_map = {"weights":saliency_weights,"saliency_mapping":lambda x,s : x[:,[3],...]},
            coordinate_system="world", 
            activation_fun = torch.nn.Identity(),
            patch_size=patch_size,
            num_patches_per_scale = num_patches_per_scale,
            num_scales = num_scales_,
            repetitions = repetitions,
            #snap = "center",
            weights = weights,
            #weights = "pyramid",
            scatter_mode = scatter_mode,
            scale_space_mode = scale_space_mode,
            #scatter_mode = "nearest",
            #weights = "uniform",
            snap = snap,
            augmentation = augmentation,
            extra_params={"moving_imgs":[img_M],
                          "padding_mode":"zeros",
                          "mode":interpolation,
                          "normalize_inputs":normalize_inputs,
                          "patch_augmentation":patch_augmentation,
                          "post_mat":post_mat},
            voxel_center_mode=voxel_center_mode,
            )
        return output_array[-1], vote_array[-1], output_affine
    

    base_list = torch.arange(num_input_channels)
    coordinate_list = torch.arange(3)
                 
    Delta = None
    if img_D is None:
        channel_setup = [
                             {"type":"img","role":"img","src":img_T,"mode":interpolation,"padding_mode":"zeros","target_channels":base_list.tolist()},
                             {"type":"coord","system":"world","target_channels":(coordinate_list+num_input_channels).tolist()},
                             {"type":"valid_mask","target_channels":[num_input_channels+3],"ref_id":0},
                        ] 
        
    else:
        channel_setup = [
                            {"type":"img","role":"img","src":img_T,"mode":interpolation,"padding_mode":"zeros","target_channels":base_list.tolist()},
                            {"type":"img","role":"delta","src":img_D,"mode":interpolation,"padding_mode":"border","target_channels":(coordinate_list+num_input_channels).tolist()},
                            {"type":"coord","system":"world","target_channels":(coordinate_list+num_input_channels+3).tolist()},
                            {"type":"valid_mask","target_channels":[num_input_channels+3*2],"ref_id":0},
                    ]
        Delta = img_D.tensor[None,...]    

    if verbose:
        print(channel_setup)

    my_model.eval()


    scales = range(num_scales)
    
   # scales = [0,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2]
    if verbose:
        print("scales: {}".format(scales))
    
    if num_scales > 1:
        s_alphas = tls.tt(scales)/(num_scales-1)
    else:
        s_alphas = tls.tt(scales)
        
    patch_sizes = (finest_patch_size_mu[None,:].cpu()*(s_alphas[:,None])+coarsest_patch_size_mu[None,:].cpu()*(1-s_alphas[:,None]))
    patch_volumes = patch_sizes.prod(dim=1)
    oversampling = oversampling
    patch_drawing_factor = oversampling*(world_array_size_mu.cpu().prod()/patch_volumes)

    if patch_stream:
        if verbose:
            print("using patch stream instead of incremental application")
        scales = [scales[-1]]            


    
    
    
    with torch.no_grad():
        for scale_i, scale in enumerate(scales):
    
            start_patch_t = time.time()
            if verbose:
                print("{} / {} ({})".format(scale_i,len(scales)-1,scale))
            
           
            if patch_stream:
                if verbose:
                    print("patch drawing factor: {}".format(patch_drawing_factor[-1]))
                repetitions = max(int((patch_drawing_factor[-1] / num_patches_per_scale).ceil().item()),min_num_patches_per_scale)
                if verbose:
                    print("repetitions: {}".format(repetitions))
                
                output_array, vote_array, output_affine = apply_stream(scale,channel_setup,repetitions,
                                                                finest_patch_size_mu,
                                                                coarsest_patch_size_mu)
            
                delta = pw.merge_results([output_array],[vote_array],weights = [1])[:,:dim,...]    
                
                
            else:
                if verbose:
                    print("patch drawing factor: {}".format(patch_drawing_factor[scale_i]))
                repetitions = max(int((patch_drawing_factor[scale_i] / num_patches_per_scale).ceil().item()),min_num_patches_per_scale)
                if verbose:
                    print("repetitions: {}".format(repetitions))
                
                output_array, vote_array, output_affine = apply(scale,channel_setup,repetitions,
                                                                finest_patch_size_mu,
                                                                coarsest_patch_size_mu)
            
                delta = pw.merge_results([output_array],[vote_array],weights = [1])[:,:dim,...]    

                if verbose:
                    print("delta shape",delta.shape)
                    print("img_T shape",img_T.tensor.shape)
                    print("img_M shape",img_M.tensor.shape)
    
            patchwork_time += time.time() - start_patch_t
            
    
            accu_media = vote_array[-1].median()
            if verbose:
                print("accu median:",accu_media)
        
            #delta = smooth_delta(delta)
        
            
            delta = torch.nn.functional.interpolate(delta, size=ref_shape.cpu().tolist(), mode='trilinear', align_corners=True)
           
            if verbose:
                print("{} {} {}".format(delta.amin(),delta.abs().mean(),delta.amax()))
            
            Delta = delta.clone() if Delta is None else Delta + delta
            
            patch_M, patch_Mg, patch_M2,patch_T, grid_torch_moved, grid_array_moved,_,_,_ = regh.plot_result(Delta,img_M,img_T,ref_affine,ref_shape,quiet = not verbose)
        
    
            img_D = pch.pw_img(Delta[0,...],ref_affine.to(dev),"none")
            
            channel_setup = [
                                 {"type":"img","role":"img","src":img_T,"mode":interpolation,"padding_mode":"zeros","target_channels":base_list.tolist()},
                                 {"type":"img","role":"delta","src":img_D,"mode":interpolation,"padding_mode":"border","target_channels":(coordinate_list+num_input_channels).tolist()},
                                 {"type":"coord","system":"world","target_channels":(coordinate_list+num_input_channels+3).tolist()},
                                 {"type":"valid_mask","target_channels":[num_input_channels+2*3],"ref_id":0},
                            ]

        delta = Delta
   
        
        # from here: reslicing
        
        img_O = img_Target
        img_O_M = img_Move
        
        
        ref_shape_ = ref_shape.to(device=dev)
        ref_affine_ = ref_affine.to(device=dev)
        ref_world_2_array, ref_array_2_torch = pch.world_2_array(ref_shape_,ref_affine_,dev=dev)
        ref_array_2_world = ref_world_2_array.inverse()
        
        if tls.PW_NEW_ARRAY_MAP:
            grid_ = tls.create_grid(ref_shape_,device=dev)*(ref_shape_[None,None,None,:]-1)
        else:
            grid_ = tls.create_grid(ref_shape_,device=dev)*(ref_shape_[None,None,None,:])
        
        coordinates_T = tls.mm_At_l2c(grid_[None,...],ref_array_2_world)
        
        coordinates_M = coordinates_T + delta
        
        interp_mat = tls.mm(img_O.affine,torch.inverse(ref_affine))
        #print(interp_mat)
        T = pch.map_2_torch(ref_shape-1).to(dev)
        interp_mat = tls.mm(interp_mat,T)
        
        grid = tls.create_grid(img_O.array_size,device=dev)*(img_O.array_size[None,None,None,:]-1)
        
        
        
        grid_torch = tls.mm_At_l2l(grid.to(dev),interp_mat)
        
        #print(grid.shape)
        #print(grid_torch.shape)
        #print(grid[:,150,150,0])
        #print(grid_torch[0,:,150,150,2])
        
        #print(coordinates_M[0,0,:,150,150])
        #print(grid_torch)
        coordinates_M_org = pch.gather_patches(coordinates_M[0,...],grid_torch)
        
        #print(coordinates_M_org[0,0,:,150,150])
        #delta_org = pch.gather_patches(delta[0,...],grid_torch)
    
        src_img = img_O_M
        undo_offset = torch.eye(4).to(dev)
        undo_offset[-1,:3] = img_M.offset
        src_affine = tls.mm(src_img.affine,undo_offset)
        src_world_2_array, src_array_2_torch = pch.world_2_array(src_img.array_size,src_affine,dev=dev)
        
       # print(img_M.offset)
      #  print(undo_offset)
        coordinates_M_org_torch_ = tls.mm_At_c2l(coordinates_M_org,src_world_2_array)
      #  print(coordinates_M_org_torch_[0,:,150,150,0])
        
        src_world_2_torch = tls.mm(src_world_2_array,src_array_2_torch)
        w2t_M = src_world_2_torch
        
        coordinates_M_org_torch = tls.mm_At_c2l(coordinates_M_org,w2t_M)
        
        end_t = time.time()
        
        return coordinates_M_org, coordinates_M_org_torch,img_D, coordinates_M
        
        
        
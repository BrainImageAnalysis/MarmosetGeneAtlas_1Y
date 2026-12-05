
import torch
import torch.nn as nn
import torch
import time
from datetime import date
import types
#from .tools import *
from . import tools as tls
import math
from . import augment as aug
from .sampling import compute_sample_saliency_img,compute_sample_pdf
import copy
import numpy as np
from . import layers 
import matplotlib.pyplot as plt
from .settings import pw_settings 


# MARK FOR CHANGES IN ARRAY MAPPING: NEW_ARRAY_MAP

class R_ID():
    ID_IMG = 0
    ID_LABEL = 1
    ID_COORDINATES = 2
    ID_OFFSET = 3
    ID_P2P = 4
    ID_COORD = 5
    ID_VALID_MASK = 6
    ID_DELTA = 7
    ID_APPLY = 8
    ID_INS_FEATS = 9
    ID_WARP = 10
    
    

    @staticmethod
    def get_id(query):
        if (type(query) == str):
            roles = {"img":R_ID.ID_IMG,
                     "label":R_ID.ID_LABEL,
                     "coordinates":R_ID.ID_COORDINATES,
                     "offset":R_ID.ID_OFFSET,
                     "patch_2_patch":R_ID.ID_P2P,
                     "valid_mask":R_ID.ID_VALID_MASK,
                     "coord":R_ID.ID_COORD,
                     "delta":R_ID.ID_DELTA,
                     "apply":R_ID.ID_APPLY,
                     "ins_feats":R_ID.ID_INS_FEATS,
                     "warp":R_ID.ID_WARP,
                     }
            
            if query in roles:
                return roles[query]
            else:
                raise NotImplementedError()
        assert(type(query)==int)
        return query
    





class pw_img():
    
    def compute_COM(self):
        if self.dim == 2:
            pos_grid = tls.create_grid(self.array_size,device=self.tensor.device)*tls.tt(self.array_size[None,None,:])
        else:
            pos_grid = tls.create_grid(self.array_size,device=self.tensor.device)*tls.tt(self.array_size[None,None,None,:])
            
        weights = self.tensor.abs().sum(dim=0)
        weights /= weights.sum()+0.00000000001
        center = pos_grid*weights[...,None]
        
        COM = center.sum(dim=tuple(range(self.dim)))
        COM = torch.cat([COM[None,:],torch.ones([1,1],device=COM.device)],dim=1)
        COM_world =  torch.matmul(COM,self.affine)[0,:self.dim]
        self.COM = COM_world
            
        if False:
            pos_grid = tls.create_grid(self.array_size,device=self.tensor.device)*(self.bb[:,:,:,1,:]-self.bb[:,:,:,0,:])+self.bb[:,:,:,0,:]
            weights = self.tensor.abs().sum(dim=0)
            weights /= weights.sum()+0.00000000001
            center = pos_grid*weights[...,None]
            if self.dim == 2:
                COM = center.sum(dim=(0,1))
            else:
                COM = center.sum(dim=(0,1,2))
            self.COM = COM
        
    def calculated_align_bb_offset(self,align_bb,center):
        #offset = torch.tensor([0,]*self.dim)
        offset = center.clone()
        for item in align_bb:
            dim = item[0]
            side = item[1]
            if side == -1:
                if self.dim == 2:
                    offset[dim] = self.bb[0,0,0,dim]
                else:
                    offset[dim] = self.bb[0,0,0,0,dim]
            elif side == 1:
                if self.dim == 2:
                    offset[dim] = self.bb[0,0,1,dim]
                else:
                    offset[dim] = self.bb[0,0,0,1,dim]
            else:
                print("side must be either -1 (lower) or 1 (upper)")
                raise NotImplementedError()
                
       # print(center,"  ",offset)
        return -offset
    def __init__(self, 
                 tensor,
                 affine,
                 multiscale = "none",
                 align = "none",
                 auto_init_multiscale=True,
                 crop_margins = False,
                 reference_center = None,
                 multiscale_max_depth=3,
                 multiscale_element_sizes = None,
                 voxel_center_mode = None,
                 profile=False,
                 debug=False,
                 align_bb = []):

        
        
        if profile:
            pdata = {"init":[0,0],
                     "align":[0,0],
                     "multiscale":[0,0],
                    }
            
            start = time.time()

        self.COM = None
        self.voxel_center_mode = voxel_center_mode            
            
        self.multiscale = multiscale
        self.multiscale_max_depth = multiscale_max_depth
        
       # print(tensor.shape)
        #print(len(tensor.shape))
        
        self.affine = affine.clone().to(dtype=torch.float32,device=tensor.device)
        self.affine_org = self.affine.clone()
        
        self.cropped_margins = None
        
        if crop_margins:
            self.tensor, self.affine, self.cropped_margins = tls.crop_img(tensor,self.affine.clone())
        else:
            self.tensor = tensor
        
        self.aligned = align
        
        self.dim = len(self.tensor.shape) - 1
        assert(self.dim==affine.shape[-1]-1)
        
        self.img_voxel_size = torch.norm(self.affine[:self.dim,:self.dim],dim=(0))
        self.img_voxel_size_for_multiscale = self.img_voxel_size.clone()
        
        self.channels = self.tensor.shape[0]
        self.multiscale = multiscale
        
        
        
        self.array_size = tls.tt(self.tensor.shape[1:],device=self.tensor.device)
        
        
        if tls.PW_NEW_ARRAY_MAP:
            self.array_size_mu = tls.mm(self.array_size.to(torch.float32)-1,self.affine[:self.dim,:self.dim]).abs()
            
            self.bb = tls.mm_(torch.cat([0*self.array_size[None,:],
                                         self.array_size[None,:]-1],dim=0).to(torch.float32),self.affine[None,...]).to(self.tensor.device)
        else:
            self.array_size_mu = tls.mm(self.array_size.to(torch.float32),self.affine[:self.dim,:self.dim]).abs()
            
            self.bb = tls.mm_(torch.cat([0*self.array_size[None,:],
                                         self.array_size[None,:]],dim=0).to(torch.float32),self.affine[None,...]).to(self.tensor.device)
        

        
        #self.bb = tls.mm_(torch.cat([0*self.array_size[None,:],
        #                             self.array_size[None,:]],dim=0).to(torch.float32),self.affine[None,...]).to(tensor.device)
        
        if self.dim == 2:
            self.center = (self.bb[0,0,1,:]+self.bb[0,0,0,:])/2
        else:
            self.center = (self.bb[0,0,0,1,:]+self.bb[0,0,0,0,:])/2
        
        self.offset = self.center * 0
        
        if debug:
            print("bb     before:",self.bb)
            print("center before:",self.center)        

        if profile:
            pdata["init"][0] += time.time() -  start
            pdata["init"][1] += 1
            start = time.time()
        #print("uhh")
        if align == "none":
            assert(len(align_bb) == 0)
            
        elif align == "center_of_image":
        
            if True:
                #self.offset = -self.center 
                self.offset = self.calculated_align_bb_offset(align_bb,self.center)
                if reference_center is not None:
                    self.offset += reference_center.to(self.tensor.device)
                #self.affine[-1,:self.dim] -= self.center
                self.affine[-1,:self.dim] += self.offset
                #if reference_center is not None:
                #    self.affine[-1,:self.dim] += reference_center.to(self.tensor.device)
                #    self.center = reference_center.to(self.tensor.device)  
                #else:
                #    self.center[:] = 0
                self.center += self.offset 
            else:
                self.offset = -self.center 
                self.affine[-1,:self.dim] += self.offset
                if reference_center is not None:
                    self.affine[-1,:self.dim] += reference_center.to(self.tensor.device)
                    self.center = reference_center.to(self.tensor.device)  
                else:
                    self.center[:] = 0
            
         #   print("###### A ######")
          #  print(self.affine[-1,:self.dim])
          #  print(self.center)
          
            #if tls.PW_NEW_ARRAY_MAP:
            #    self.bb = tls.mm_(torch.cat([0*self.array_size[None,:],
            #                                 self.array_size[None,:]-1],dim=0).to(torch.float32),self.affine[None,...]).to(self.tensor.device)
            #else:
            #    self.bb = tls.mm_(torch.cat([0*self.array_size[None,:],
            #                             self.array_size[None,:]],dim=0).to(torch.float32),self.affine[None,...]).to(self.tensor.device)
        elif align == "top_left_of_image":
            raise NotImplementedError()
        elif align == "center_of_mass":
            #pos_grid = tls.create_grid(self.array_size,device=tensor.device)*(self.bb[:,:,:,1,:]-self.bb[:,:,:,0,:])+self.bb[:,:,:,0,:]
            #weights = tensor.abs().sum(dim=0)
            #weights /= weights.sum()+0.00000000001
            #center = pos_grid*weights[...,None]
            #if self.dim == 2:
            #    COM = center.sum(dim=(0,1))
            #else:
            #    COM = center.sum(dim=(0,1,2))
            self.compute_COM()
            
            self.offset = self.calculated_align_bb_offset(align_bb,self.COM )
            #self.offset = -self.COM 
            #assert(reference_center is None)
            if reference_center is not None:
                self.offset += reference_center.to(self.tensor.device)
            self.affine[-1,:self.dim] += self.offset
            self.center += self.offset 

           # raise NotImplementedError()
        else:
            raise NotImplementedError()
            
        if profile:
            pdata["align"][0] += time.time() -  start
            pdata["align"][1] += 1
            start = time.time()
            

        if tls.PW_NEW_ARRAY_MAP:
            self.bb = tls.mm_(torch.cat([0*self.array_size[None,:],
                                         self.array_size[None,:]-1],dim=0).to(torch.float32),self.affine[None,...]).to(self.tensor.device)
        else:
            self.bb = tls.mm_(torch.cat([0*self.array_size[None,:],
                                     self.array_size[None,:]],dim=0).to(torch.float32),self.affine[None,...]).to(self.tensor.device)

        if debug:
            print("bb     adjusted:",self.bb)
            print("center adjusted:",self.center)        
        
        self.A_world_2_array, self.A_array_2_torch = world_2_array(self.array_size,self.affine,dev=self.tensor.device)
        
        self.A_world_2_torch = tls.mm(self.A_world_2_array,self.A_array_2_torch)
        
        
            
        self.compute_multiscale_buffer_valid = False
        
        self.multiscale_element_sizes = multiscale_element_sizes

                     
        self.multiscale_imgs = [self.tensor]
        if auto_init_multiscale:# and self.multiscale in ["avg","max","gauss"]:
            self.create_multiscale_buffer()

        if profile:
            pdata["multiscale"][0] += time.time() -  start
            pdata["multiscale"][1] += 1
            start = time.time()

        if profile:
                    for key in pdata:
                        if pdata[key][0] > 0.0001:
                            print(key,"   ",pdata[key][0]/pdata[key][1],"   avg over ",pdata[key][1])
                    #else:
        #    assert(self.multiscale=="none")
            
    def create_multiscale_buffer(self):
        self.compute_multiscale_buffer_valid = True
        self.multiscale_imgs = [self.tensor]
        
        if self.multiscale_element_sizes is None:
            sigma = (1.5,) * self.dim
            if self.multiscale in ["gauss","lanczos","one_hot_label","scale"]:
                if self.multiscale=="one_hot_label":
                    method = "one_hot_label"
                elif self.multiscale=="gauss":
                    method = "gauss"
                    #sigma = (1.5,) * self.dim
                    sigma = (1.25,) * self.dim
                elif self.multiscale=="lanczos":
                    method = "lanczos"
                    sigma = (1.5,) * self.dim
                elif self.multiscale == "scale":
                    method = "scale"
                else:
                    raise NotImplementedError()
                for d in range(self.multiscale_max_depth):
                #while True:
                    #sigma = (1.5,) * self.dim
                    t_half = layers.downscale_half(self.multiscale_imgs[-1][None,...],method,sigma=sigma,
                        voxel_center_mode=self.voxel_center_mode)[0,...]
                    if t_half.data_ptr() != self.multiscale_imgs[-1].data_ptr():
                            self.multiscale_imgs += [t_half]            
                    else:
                        break
            else:
                assert(self.multiscale=="none")
        
        else:
            sigma = (1.5,) * self.dim
            if self.multiscale in ["gauss","none","scale","one_hot_label"]:
                method = self.multiscale
                
                current_esize = self.img_voxel_size_for_multiscale.clone()
                #self.multiscale_img_element_size = [current_esize[None,:]]
                
                #we set the spatial resolution for the first image to 0
                self.multiscale_img_element_size = [current_esize[None,:]*0]
                
                
                #print("#############################")
                for new_esize in self.multiscale_element_sizes:
                    
                   # print(new_esize)
                    new_element_size = tls.tt(new_esize,
                                              dtype=torch.float32,
                                              device=current_esize.device).clone()
                   # print(new_element_size.device)
                    #print(current_esize.device)
                    sigma_scale = new_element_size / current_esize
                    #sigma = (1.5,) * self.dim
                    sigma = 1.5/2 * sigma_scale
                    
                   # print("sigma_scale :",sigma_scale)
                    #sigma = 1.5 * sigma_scale
                    #sigma = 1.5 * sigma_scale
                    
                    #print(sigma_scale)
                    #print(sigma)
                    
                    t_half, current_esize = layers.downscale_img(
                        self.multiscale_imgs[-1][None,...],
                        element_size=current_esize.clone(),
                        new_element_size=new_element_size,
                        method=method,
                        voxel_center_mode=self.voxel_center_mode)
                    t_half = t_half[0,...]
                    #print(t_half.shape)
                    #print(self.multiscale_imgs[-1].shape)
                    if t_half.data_ptr() != self.multiscale_imgs[-1].data_ptr():
                            self.multiscale_imgs += [t_half]
                            self.multiscale_img_element_size += [current_esize[None,:]]
                    else:
                 #       print("break")
                        break
                self.multiscale_img_element_size = torch.cat(self.multiscale_img_element_size,dim=0)
               
            else:
                raise NotImplementedError()
    
    def delete_multiscale_buffer(self):
        self.compute_multiscale_buffer_valid = False
        self.multiscale_imgs = [self.tensor]
            
    def get_array(self,img_voxel_size):
        assert(self.multiscale=="none" or self.compute_multiscale_buffer_valid)
        if img_voxel_size is None:
            return self.multiscale_imgs[0]
        #e_org = tls.tt(self.img_voxel_size).to("cpu")
        if self.multiscale_element_sizes is None:
            e_org = tls.tt(self.img_voxel_size_for_multiscale).to("cpu")
            e_req = tls.tt(img_voxel_size.to("cpu"))
            scale = int(torch.clamp(e_req/e_org,min=1).min().floor().item()) - 1
            scale = max(min(len(self.multiscale_imgs)-1,scale),0)
           # print("{} {} {} {} {}".format(scale,len(self.multiscale_imgs)-1,e_req,e_org,e_req/e_org))
           
            return self.multiscale_imgs[scale]
        else:
            better_scales = torch.where(torch.amax(self.multiscale_img_element_size < img_voxel_size[None,:],dim=1))[-1]
            
            if better_scales.numel()>0:
                scale = better_scales[-1].item()
            else: 
                scale = len(self.multiscale_imgs) - 1
            
            #scale = ((self.multiscale_img_element_size - img_voxel_size[None,:])**2).sum(dim=1).argmin().item()
            
        #    print("{} {}".format(scale,len(self.multiscale_imgs)-1))
            return self.multiscale_imgs[scale]
            #raise NotImplementedError()
            #TODO find closest index in self.multiscale_img_element_size !
            
    def cuda(self):
        return (pw_img(self.tensor.to("cuda"),self.affine.to("cuda"),self.multiscale ))
            
    
    

def create_wobble_field(ref_img,
                        wobble_scales = [16,8,4],
                        gauss_width = 3,
                        wobble_fact = 1.):
    
    dev = ref_img.tensor.device
    dim = ref_img.dim
    img_voxel_size = ref_img.img_voxel_size
    
    smoothed_img = None
    for wsi,ws in enumerate(wobble_scales):
        
       # f = 1/ws
        #wobble_shape = (ref_img.array_size*f).round().to(dtype=torch.int32).tolist()
       # distortion =  img_voxel_size * wobble_fact * ws/2
        
        f = img_voxel_size/tls.tt(ws)
        wobble_shape = (ref_img.array_size*f).round().to(dtype=torch.int32).tolist()
        distortion =  wobble_fact * ws/2
        
        if dim == 2:
            distortion = distortion[None,:,None,None].to(dev)
        else:
            distortion = distortion[None,:,None,None,None].to(dev)
            
        if smoothed_img is not None:
            wobble_ = torch.nn.functional.interpolate(smoothed_img, 
                                                   size=wobble_shape, 
                                                   mode='bilinear' if dim == 2 else "trilinear", 
                                                   align_corners=True)
        
        
            wobble_ += torch.randn([1,dim]+wobble_shape,device=dev)*distortion
        else:
            wobble_ = torch.randn([1,dim]+wobble_shape,device=dev)*distortion
        
        kernel_size = tls.tt((gauss_width,)*dim)
        
        kernel = tls.gauss(w_size=kernel_size.tolist(),norm="sum")
        kernel = kernel.to(device=dev)
        
        kernel = kernel[None,None,:]
        
        reps = [1 for a in range(len(kernel.shape))]
        reps[0] = dim
        kernel = kernel.repeat(reps)
            
        
        smoothed_img = wobble_
        for a in range(3):
           # print(smoothed_img.shape)
            smoothed_img = layers.ND_OPS.FConv(dim,smoothed_img, 
                                        kernel, 
                                        padding=gauss_width//2,
                                        groups=dim)
            
        
    scales = tls.tt(ref_img.array_size)/tls.tt(wobble_shape,device=dev)
    #print(scales)
    affine = ref_img.affine
    scale_mat = torch.eye(dim+1)
    scale_mat[:dim,:dim] = torch.diag(scales)
    affine_new = tls.mm(scale_mat.to(dev),affine)
    img_warp_offset = pw_img(smoothed_img[0,...], affine_new)
    return img_warp_offset




def get_patch_sizes(finest_patch_size_mu,
                    coarsest_patch_size_mu,
                    scale_space_mode,
                    num_scales):
    dev = finest_patch_size_mu.device
    finest_patch_size_mu_ = tls.tt(finest_patch_size_mu,device=dev,dtype=torch.float32) 
    coarsest_patch_size_mu_ = tls.tt(coarsest_patch_size_mu,device=dev,dtype=torch.float32)
    
    patch_size_mu_list = []
    
    for scale in range(num_scales):
        if type(scale_space_mode) == list:
            alpha = scale_space_mode[scale]
            
            if type(alpha) == torch.Tensor:
                patch_size_mu = alpha.to(device=dev)
            else:
                patch_size_mu = coarsest_patch_size_mu_*(1-alpha) + finest_patch_size_mu_*(alpha)
        
        elif scale_space_mode == "exp":
            if num_scales > 1:
                k = torch.log(finest_patch_size_mu_/coarsest_patch_size_mu_)/math.log(num_scales)
            else:
                k = torch.tensor(0)
            assert(k.amin()<=0)
        
            patch_size_mu = coarsest_patch_size_mu_*(scale+1)**k
            
            
        elif scale_space_mode == "lin":
            if num_scales > 1:
                alpha = scale/(num_scales-1)
            else:
                alpha = 1
        
            patch_size_mu = coarsest_patch_size_mu_*(1-alpha) + finest_patch_size_mu_*(alpha)
        patch_size_mu_list += [patch_size_mu[None,...]]
        
    return torch.cat(patch_size_mu_list,dim=0)
    




        


def sample_patches(ref_shape,
                    ref_affine,
                    finest_patch_size_mu = None,
                    coarsest_patch_size_mu = None,
                    dev = "cpu",
                    channel_setup = [
                                         #{"type":"img","role":"img","src":None,"affine":None,"mode":"bilinear","padding_mode":"zeros","target_channels":[0,1,2]},
                                         #{"type":"img","role":"label","src":None,"affine":None,"mode":"nearest","padding_mode":"zeros","target_channels":[3,4,5]},
                                         {"type":"img","role":"img","src":None,"mode":"bilinear","padding_mode":"zeros","target_channels":[0,1,2]},
                                         {"type":"img","role":"label","src":None,"mode":"nearest","padding_mode":"zeros","target_channels":[3,4,5]},
                                         {"type":"coordinates","system":"torch","target_channels":[6,7]},
                                         {"type":"offset","src":None,"mode":"bilinear","padding_mode":"border"},
                                         #{"type":"coordinates","system":"torch","target_channels":[6,7],"offset":{"src":None,"mode":"bilinear","padding_mode":"border"}},
                                         {"type":"patch_2_patch","target_channels":[8,9]},
                                         {"type":"valid_mask","target_channels":[10],"ref_id":0},
                                    ],
                    saliency_map = None, #{"src_id":1,"channels":[0,1,2],"weights":{"bg":1,"classes":1}},
                    coordinate_system="world", 
                    patch_size=(32,32),
                    num_patches_per_scale = 1,
                    num_scales = 1,
                    set_out_scale = -1,
                    scale_space_mode = pw_settings.default_scale_space_mode,
                 #   best_patch_resolution = None,
                    snap = "center",
                    noise = False,
                    augmentation = None, #augmentation = {"A_rot1":{"angle":360,"weights":[1,1]},"A_rot2":{"angle":360,"weights":[1,1]},"A_scale2":[0.5,2.0],}
                    channel_augmentation = None,
                    patch_info = None,
                    patch_centers = None, #  between 0 .. 1, shape [num_patches_per_scale,dim]
                    voxel_center_mode = None,
                       ):
        
    
    #patch_centers = torch.zeros([num_patches_per_scale,2])
    #patch_centers[:,0] = 0.1
    #patch_centers[:,1] = 0.2

    #print(scale_space_mode)
    
    ch_setup = copy.copy(channel_setup)
    
    set_out_scale = num_scales if set_out_scale == -1 else set_out_scale 
    
    src_trafo = ref_affine.to(dev)
    array_size = tls.tt(ref_shape).to(dev)
    dim = array_size.shape[0]
    
    patch_size_t = tls.tt(patch_size,device=dev)

    # we do all computations in axis aligned space
    # using physical pixel resolution
    # img_voxel_size = torch.svd(src_trafo[:dim,:dim]).S.abs().flip(dims=(0,))
    
    
    #array_size_mu = tls.mm(array_size.to(torch.float32),src_trafo[:dim,:dim]).abs()
    
    
    assert(dim == len(patch_size))
    assert(ref_affine.shape[0] == len(patch_size)+1)
    assert(ref_affine.shape[1] == len(patch_size)+1)

    channel_map, channel_mask, channel_mask_batch, num_channels, valid_mask_id, channel_labels, channel_ids = get_channel_setup(
                      ch_setup,
                      ref_shape,
                      ref_affine,
                      num_scales,
                      dev)       
    
    patch_size_t_ = patch_size_t.to("cpu").tolist()
    patches = torch.zeros([num_patches_per_scale]+[num_channels*num_scales]+patch_size_t_,device=dev)
    
    grid = tls.create_grid(patch_size_t,device=dev)
    
    A_world_2_array, A_array_2_torch = world_2_array(ref_shape,ref_affine,dev=dev)
    
    # temporarily map to voxel coordinates, 
    # then to the original affine world space    
    # print("uhh")
    
    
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
    
    
    if patch_info is not None:
        for scale in range(num_scales):
            #pass
            channel_offset = scale * num_channels
            
           
            voxel_resolution = patch_info["voxel_resolution"][scale]
            #voxel_resolution = patch_info["voxel_resolution_all"][:,scale,...]
            
            A_world = patch_info["A_world"][:,scale,...]
            A_array = patch_info["A_array"][:,scale,...]
            A_torch = patch_info["A_torch"][:,scale,...]
            A_rel = patch_info["A_p2p"][:,scale,...]
            print_patches(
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


        channel_scale_mask = torch.arange(num_scales)[:,None].repeat([1,max(num_channels,1)]).view(-1)
        
        new_patch_info = {
            "channel_mask":channel_mask_batch,
            "channel_map":channel_map,
            "channel_scale_mask":channel_scale_mask,
            "channel_input_map": tls.tt([channel_map[a] for a in range(len(channel_map))]),
            "channel_labels":channel_labels,
            "channel_ids":channel_ids,
            "A_world":patch_info["A_world"],
            "A_array":patch_info["A_array"],
            "A_torch":patch_info["A_torch"],
            "A_p2p":patch_info["A_p2p"],
            "voxel_resolution":patch_info["voxel_resolution"],
            "patch_center_world":patch_info["patch_center_world"],
            }
        
        return patches, new_patch_info
 
    
    
    if augmentation is not None:
        
        # we currently don't allow any new spatial augmentation when using existing trafos
        ##assert(existing_patch_info is None)
        aug_mat,_ = aug.draw_augmentation_mat(augmentation=augmentation,
                                            n_samples=num_patches_per_scale,
                                            dim=dim,
                                            device=dev)
        if channel_augmentation is not None:
            ch_aug_mat = torch.eye(dim+1).unsqueeze(0).repeat([num_patches_per_scale,num_channels,1,1]).to(dev)
            for caug in channel_augmentation:            
                ch_aug_mat_,_ = aug.draw_augmentation_mat(augmentation=caug["augmentation"],
                                                    n_samples=num_patches_per_scale,
                                                    dim=dim,
                                                    device=dev)
                
                ch_aug_mat[:,channel_mask[caug["src_id"]],...] = ch_aug_mat_[:,None,...]
                
                
                    
    
    rand_offsets = None
    patch_size_mu = None
    
    A_all = []
    A_all_p2p = []
    T_aug = None
    A = None
    voxel_resolution_all = []
    T_patch_center_world_all = []
    
    
    
    
    for scale in range(num_scales):
        if scale < set_out_scale + 1:
            patch_center_pos = None
            if (saliency_map is not None):# and ((patch_centers is None) or (scale==0)):
                patch_center_pos = sample_positions_from_saliency_map(
                                     scale,
                                     num_patches_per_scale,
                                     num_channels,
                                     ch_setup,
                                     saliency_map,
                                     channel_mask,
                                     valid_mask_id,
                                     patches,
                                     noise = noise,
                                     mode = "from_img" if scale == 0 else "from_patch_batch",
                                     trafos = {"T_temp_2_world":T_temp_2_world,
                                               "array_size_mu":array_size_mu,
                                               }
                                     )
                                    #T_temp_2_world ? 
            elif patch_centers is not None:
                assert(patch_centers.shape[0] == num_patches_per_scale)
                assert(patch_centers.shape[1] == dim)
                patch_center_pos = patch_centers.to(device=dev)
                if scale == 0:
                    patch_center_pos = patch_centers.to(device=dev)
                else:
                    patch_center_pos = torch.zeros([num_patches_per_scale,dim],device=dev)
                    patch_center_pos[:] = 0.5
                    
            
            A, A_rel, rand_offsets, patch_size_mu = sample_coordinates_step(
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
                                    voxel_center_mode = voxel_center_mode,
                                    )
            
            T_patch_center = rand_offsets[:,-1,:dim] + patch_size_mu/2.0 
            
            
            #  augmentation trafo with respect to patch center
            if augmentation is not None:
                if scale == 0:
                        T_center = rand_offsets.clone() 
                        T_center[:,-1,:dim] += patch_size_mu/2.0
                    
                        T_aug = tls.mm(torch.inverse(T_center),aug_mat)
                        T_aug = tls.mm(T_aug,T_center)
                        
                        if channel_augmentation is not None:
                            #ch_aug_mat_ = tls.mm(ch_aug_mat,aug_mat[:,None,...])
                            ch_aug_mat_ = tls.mm(aug_mat[:,None,...],ch_aug_mat)
                            T_ch_aug_mat = tls.mm(torch.inverse(T_center[:,None,...]),ch_aug_mat_)
                            T_ch_aug_mat = tls.mm(T_ch_aug_mat,T_center[:,None,...])
                            
            else:
                T_aug = torch.eye(dim+1).to(device=dev)
                
            
            
            
            A_world_aug_ch = None
            if channel_augmentation is not None:
                A_aug_ch = tls.mm(A[:,None,...],T_ch_aug_mat)            
                A_world_aug_ch = tls.mm(A_aug_ch,T_temp_2_world)
            
            
            A_aug = tls.mm(A,T_aug)
            
            A_world = tls.mm(A_aug,T_temp_2_world)
            
            T_patch_center_world = tls.mm_(T_patch_center[:,None,None,:],T_aug)
            T_patch_center_world = tls.mm_(T_patch_center_world,T_temp_2_world)
            #this needs to be checked if correct (not used yet)
            
            
            # all matrices map from [0..1] to either world, 
            # array or rel torch image coordinates
            A_array = tls.mm(A_world,A_world_2_array)
            A_torch = tls.mm(A_array,A_array_2_torch)
            
            channel_offset = scale * num_channels
            
            #voxel_resolution = patch_size_mu / patch_size_t
            if tls.PW_NEW_ARRAY_MAP:
                voxel_resolution = patch_size_mu / (patch_size_t-1)
            else:
                voxel_resolution = patch_size_mu / (patch_size_t)
                
            voxel_resolution_all += [voxel_resolution]
            # collect requested patches
            print_patches(
                            ch_setup,
                            channel_offset, 
                            channel_mask,
                            patches,
                            grid,
                            A_world,
                            A_array,
                            A_torch,
                            A_rel,
                            voxel_resolution,
                            A_world_aug_ch=A_world_aug_ch)
        
        #if scale < set_out_scale + 1 -> fill with last values. Patches would be unvalid anyway
        A_all += [A_world[:,None,...]]
        if A_rel is not None:
            A_all_p2p += [A_rel[:,None,...]]
            
            # this actually does the same job, so we don't need A_rel:
            if len(A_all)>1 and False:
                p2p = tls.mm(tls.mm(A_all[-1],A_all[-2].inverse()),tls.standard2torch(dim,dev))
                A_all_p2p += [p2p]
                #print("##########################")
                #print(A_rel[5,None,...])
                #print("->")
                #print(p2p[5,...])
                #print("##########################")
                
            
        T_patch_center_world_all += [T_patch_center_world]
    
    A_all = torch.cat(A_all,dim=1)
    A_all_array = tls.mm(A_all,A_world_2_array)
    A_all_torch = tls.mm(A_all_array,A_array_2_torch)
    
    A_all_p2p = torch.cat(A_all_p2p,dim=1)
    
    
    
    #voxel_resolution_all = torch.cat(voxel_resolution_all,dim=1)

    channel_scale_mask = torch.arange(num_scales)[:,None].repeat([1,max(num_channels,1)]).view(-1)
    
    patch_info = {
        "channel_mask":channel_mask_batch,
        "channel_map":channel_map,
        "channel_scale_mask":channel_scale_mask,
        "channel_input_map": tls.tt([channel_map[a] for a in range(len(channel_map))]),
        "channel_labels":channel_labels,
        "channel_ids":channel_ids,
      #  "voxel_resolution":voxel_resolution,
        "A_world":A_all,
        "A_array":A_all_array,
        "A_torch":A_all_torch,
        "A_p2p":A_all_p2p,
        #"A_aug":aug_mat if augmentation is not None else None,
        "voxel_resolution":voxel_resolution_all,
        "patch_center_world":T_patch_center_world_all,
        }
    
        # Relationship between A_p2p and A_world:
        # -> A_p2p can be computed from A_world
        #
        # T = torch.eye(dim+1)
        # T[:dim,:dim] = torch.diag(2.0/tls.tt([1,1.])).flip(dims=(1,))
        # T[-1,:] = tls.tt((-1,)*dim+(1,))
        # T = T.inverse()
        # print(T)
        # b = 1
        # s = 2
        # print(tls.mm(A_p2p[b,s,...],T))
        # A_s0 = A_world[b,s-1,...]
        # A_s1 = A_world[b,s,...]
        # print(tls.mm(A_s1,A_s0.inverse()))
    
    
    
    if augmentation is not None:
        patch_info["A_aug"] =  aug_mat
    
    return patches, patch_info
    



def print_patches(
                channel_setup,
                channel_offset, 
                channel_mask,
                patches,
                grid,
                A_world,
                A_array,
                A_torch,
                A_rel,
                voxel_resolution,
                A_world_aug_ch = None #remove this feature ?
                ):
    
   # print("print_patches voxel_resolution :",voxel_resolution )
    dim = A_world.shape[-1] - 1
    dev = A_world.device
    
    world_offset = None
 #   store_offset = None
    
    
    for item,indx in zip(channel_setup,range(len(channel_setup))):
        
        if item["type"] == "offset":
            
            #
            
            I_w2a, I_a2t = world_2_array(item["src"].tensor.shape[1:],
                                         item["src"].affine,dev)
            T_a = tls.mm(A_world,I_w2a)
            T_t = tls.mm(T_a,I_a2t)
            
            grid_torch = tls.mm_(grid,T_t)
            tmp = gather_patches(item["src"].get_array(voxel_resolution),
                        grid_torch,
                        padding_mode=item["padding_mode"],
                        mode=item["mode"])
           
            check_ = False
            if "role" in item and item["role"] == "apply":
                world_offset = tmp
                check_ = True
                
            if "target_channels" in item:
                cmask_s = tls.tt(channel_mask[indx]) + channel_offset
                patches[:,cmask_s,...] = tmp 
                check_ = True
                
            if not check_:
                print("you are computing a wobble field, but not using it!")
            
    
    for item,indx in zip(channel_setup,range(len(channel_setup))):
        
        #if item["type"] == "offset":
            #if 
        if item["type"] in ["offset"]:
            continue
        
        cmask_s = tls.tt(channel_mask[indx]) + channel_offset
        
        if item["type"] in ["img","valid_mask"]:
            I_w2a, I_a2t = world_2_array(item["src"].tensor.shape[1:],item["src"].affine,dev)
            
            if world_offset is None:
                if A_world_aug_ch is not None:
                    A_world_ = A_world_aug_ch[:,channel_mask[indx],...][:,0,...]
                    T_a = tls.mm(A_world_,I_w2a)
                else:
                    T_a = tls.mm(A_world,I_w2a)
                T_t = tls.mm(T_a,I_a2t)
                
                #tls.mm_(tls.mm_(grid,A_world),I_w2a)[...,0].amax()
                #tls.mm_(grid,T_t)[...,0].amax()
                #tls.mm_(tls.mm_(tls.mm_(grid,A_world),I_w2a),I_a2t)[...,0].amax()
                grid_torch = tls.mm_(grid,T_t)
            else:
                assert(A_world_aug_ch is None)
                
                #grid_world = tls.mm_(grid,T_t)
                
                T_w2t = tls.mm(I_w2a,I_a2t)
                
                grid_world = tls.mm_At_l2c(grid[None,...],A_world) + world_offset
                grid_torch = tls.mm_At_c2l(grid_world,T_w2t)
                
                
            tmp = gather_patches(item["src"].get_array(voxel_resolution),
                        grid_torch,
                        padding_mode=item["padding_mode"],
                        mode=item["mode"])
            
            patches[:,cmask_s,...] = tmp
            
        elif item["type"] == "coord":
            if item["system"] == "world":
                if A_world_aug_ch is not None:
                    T = A_world_aug_ch[:,channel_mask[indx],...][:,0,...]
                else:
                    T = A_world
            elif item["system"] == "array":
                T = A_array
            elif item["system"] == "torch":
                T = A_torch
                
            
                
            tmp = tls.mm_(grid,T).permute([0,3,1,2] if dim == 2 else [0,4,1,2,3])
            
            if world_offset is None:
                patches[:,cmask_s,...] = tmp 
            else:
                patches[:,cmask_s,...] = tmp + world_offset
            
            
        
        elif item["type"] == "p2p":
            tmp = tls.mm_(grid,A_rel).permute([0,3,1,2] if dim == 2 else [0,4,1,2,3])
            patches[:,cmask_s,...] = tmp


def print_patches_(
                channel_setup,
                channel_offset, 
                channel_mask,
                patches,
                grid,
                A_world,
                A_array,
                A_torch,
                A_rel,
                voxel_resolution,
                A_world_aug_ch = None):
    
   # print("print_patches voxel_resolution :",voxel_resolution )
    dim = A_world.shape[-1] - 1
    dev = A_world.device
    for item,indx in zip(channel_setup,range(len(channel_setup))):
        
        cmask_s = tls.tt(channel_mask[indx]) + channel_offset
        
        if item["type"] in ["img","valid_mask"]:
            I_w2a, I_a2t = world_2_array(item["src"].tensor.shape[1:],item["src"].affine,dev)
            
            if A_world_aug_ch is not None:
                A_world_ = A_world_aug_ch[:,channel_mask[indx],...][:,0,...]
                T_a = tls.mm(A_world_,I_w2a)
            else:
                T_a = tls.mm(A_world,I_w2a)
            T_t = tls.mm(T_a,I_a2t)
            
            
            grid_torch = tls.mm_(grid,T_t)
            tmp = gather_patches(item["src"].get_array(voxel_resolution),
                        grid_torch,
                        padding_mode=item["padding_mode"],
                        mode=item["mode"])
            
            patches[:,cmask_s,...] = tmp
            
        elif item["type"] == "coord":
            if item["system"] == "world":
                if A_world_aug_ch is not None:
                    T = A_world_aug_ch[:,channel_mask[indx],...][:,0,...]
                else:
                    T = A_world
            elif item["system"] == "array":
                T = A_array
            elif item["system"] == "torch":
                T = A_torch
                
            
                
            tmp = tls.mm_(grid,T).permute([0,3,1,2] if dim == 2 else [0,4,1,2,3])
            
            
            if "offset" in item:
                warp_offset = item["offset"]
                I_w2a, I_a2t = world_2_array(warp_offset["src"].tensor.shape[1:],
                                             warp_offset["src"].affine,dev)
                
                T_a = tls.mm(A_world,I_w2a)
                T_t = tls.mm(T_a,I_a2t)
                
                
                grid_torch = tls.mm_(grid,T_t)
                tmp_offset = gather_patches(warp_offset["src"].get_array(voxel_resolution),
                            grid_torch,
                            padding_mode=warp_offset["padding_mode"],
                            mode=warp_offset["mode"])
                
                patches[:,cmask_s,...] = tmp + tmp_offset
            else:
                #"offset":{"src":None,"mode":"bilinear","padding_mode":"zeros"}
                patches[:,cmask_s,...] = tmp
            
            
            
        
        elif item["type"] == "p2p":
            tmp = tls.mm_(grid,A_rel).permute([0,3,1,2] if dim == 2 else [0,4,1,2,3])
            patches[:,cmask_s,...] = tmp
            
            
# where to map what ?            
def get_channel_setup(ch_setup,
                  ref_shape,
                  ref_affine,
                  num_scales,
                  dev):
    
    channel_map = {}
    channel_mask = {}
    channel_labels = {}
    channel_mask_batch = {}
    
    num_channels = 0
    channel_test = []
    valid_mask = False
    for item,indx in zip(ch_setup,range(len(ch_setup))):
        if "target_channels" not in item:
        #if item["type"] in ["offset"]:
            continue
        
        target_channel = item["target_channels"]
        valid_mask = valid_mask or item["type"] == "valid_mask"
        #if item["type"] == "img":
        nch = len(target_channel)
        #role = item["role"] if "role" in item else item["type"]
        role = R_ID.get_id(item["role"] if "role" in item else item["type"])
        
        #TODO: switch to int from string 
        #role = role_str_2_id()
        
        
        for t in target_channel:
            channel_map[t] = role
        channel_mask[indx] = target_channel
        channel_labels[indx] = role
        #channel_labels[1][role] = indx
        channel_test += target_channel
        num_channels += nch
        
        if "affine" in item:
            src_affine = item["src"].affine#item["affine"]
            src_shape =  item["src"].tensor.shape
            
            src_max = tls.mm_(tls.tt(src_shape[1:],dtype=torch.float32)[None,:],src_affine)[0,0,:]
            src_min = tls.mm_(tls.tt([0,0],dtype=torch.float32)[None,:],src_affine)[0,0,:]
            
            ref_max = tls.mm_(tls.tt(ref_shape,dtype=torch.float32)[None,:],ref_affine)[0,0,:]
            ref_min = tls.mm_(tls.tt([0,0],dtype=torch.float32)[None,:],ref_affine)[0,0,:]
            
            if (ref_max - src_max).abs().max()>0.0001 or (ref_min - src_min).abs().max()>0.0001:
                print("WARNING: Src image {} is rotated or shifted.".format(indx))
                print("WARNING: This should not be a problem, as long both images overlap in world coordinates as intendet.")
                
    
    
    channel_ids = torch.zeros(num_channels,dtype=torch.int)
#    channel_sub_augmentation_id = torch.zeros(num_channels,dtype=torch.int)    
    for item,indx in zip(ch_setup,range(len(ch_setup))):
        if "target_channels" not in item:
        #if item["type"] in ["offset"]:
            continue
        
        cmask_s = torch.zeros(num_channels,dtype=torch.bool)
        cmask_s[channel_mask[indx]] = True
        channel_ids[channel_mask[indx]] = indx
        cmask_s = cmask_s.repeat(num_scales)
        channel_mask_batch[indx] = cmask_s
#        if "augmentation" in item:
#            channel_sub_augmentation_id[]
        
    channel_ids = channel_ids.repeat(num_scales)
        
    channel_test = torch.tensor(channel_test)
    assert(len(channel_test.unique()) == len(channel_test))
    
    #valid_mask_indx = None
    valid_mask_id = None
    if valid_mask:
       valid_mask_id = np.where([v["type"]=='valid_mask' for v in ch_setup])[0].item()
       ref_img = ch_setup[valid_mask_id]["ref_id"]
       v_shape = list(ch_setup[ref_img]["src"].tensor.shape)
       v_shape[0] = 1
       
       #valid_mask_src = torch.ones(v_shape,device=dev)
       valid_mask_src = pw_img(torch.ones(v_shape,device=dev),
                               ref_affine)    
       ch_setup[valid_mask_id]["mode"] = "nearest"
       ch_setup[valid_mask_id]["src"] = valid_mask_src
       #ch_setup[valid_mask_id]["affine"] = ref_affine
       ch_setup[valid_mask_id]["padding_mode"] = "zeros"
       #valid_mask_indx = ch_setup[valid_mask_id]["target_channels"]
   
    
#    channel_map adds labels to the different channel (only for scale==0)
#    Out  [1]: {0: 'img', 1: 'img', 2: 'img', 3: 'img', 4: 'img', 5: 'img', 6: 'label', 7: 'label', 8: 'coord', 9: 'coord', 10: 'p2p', 11: 'p2p', 12: 'valid_mask'}

#    channel_mask shows which channl_setup list item maps to which patch channel (only for scale==0)
#    Out  [2]: {0: [0, 1, 2], 1: [3, 4, 5], 2: [6, 7], 3: [8, 9], 4: [10, 11], 5: [12]}

#    channel_mask_batch the binary mask for each channl_setup list item including all scales
#    Out  [3]: {0: tensor([ True,  True,  True, False, False, False, False, False, False, False,
        #False, False, False,  True,  True,  True, False, False, False, False,
        #False, False, False, False, False, False,  True,  True,  True, False,
        #False, False, False, False, False, False, False, False, False]), 1: ....
#        
    return channel_map, channel_mask, channel_mask_batch, num_channels, valid_mask_id, channel_labels, channel_ids



def sample_positions_from_saliency_map(scale,
                     num_patches_per_scale,
                     num_channels,
                     ch_setup,
                     saliency_map,
                     channel_mask,
                     valid_mask_id,
                     patches = None,
                     noise = False,
                     mode = None,
                     sampling = "training",
                     trafos = None,
                     ):
    patching_strategy = None
    #if scale == 0:
    
    if mode == "from_img" or mode == "from_img_inference":
    
        

        if mode == "from_img":
            src = ch_setup[saliency_map["src_id"]]
            
           # print("src[src].tensor : ",src["src"].tensor.amin(),src["src"].tensor.amax())
            saliency_img = compute_sample_saliency_img(src["src"].tensor[None,saliency_map["channels"],...])
        else:
            saliency_img = compute_sample_saliency_img(saliency_map["tensor"][None,...])
            assert(False)
            #not considering Trafo yet

        if "post-process" in saliency_map:
            p_process = saliency_map["post-process"]
            saliency_img = p_process(saliency_img)
        

        pdf_raw = compute_sample_pdf(saliency_img,#saliency_img[0,...],
                                             patching_strategy="create_pdf",
                                             weights=saliency_map["weights"],
                                             sampling=sampling)[0,0,...]
        
        #
        # saliency space might be different from our working canvas
        #        
        T_temp_2_world = trafos["T_temp_2_world"]
        array_size_mu = trafos["array_size_mu"]
        A_w2t = src["src"].A_world_2_torch
        dim = A_w2t.shape[-1] - 1
        pdf_shape = [64] * dim 
        grid_pdf = tls.create_grid(pdf_shape,device=pdf_raw.device)*array_size_mu
        grid_pdf_torch = tls.mm_At_l2l(grid_pdf,tls.mm(T_temp_2_world,A_w2t))
        pdf = gather_patches(pdf_raw[None,...],grid_pdf_torch)[0,0,...]
        

        indx = torch.utils.data.WeightedRandomSampler(pdf.view(-1), 
                                                      num_patches_per_scale, 
                                                      replacement=True)
        vox_ = tls.ind2sub(pdf.shape, tls.tt(list(indx)))
        patch_center_pos = torch.stack(vox_,dim=-1).to(dtype=torch.float32,device=pdf.device) #
        
        
        if noise:
            patch_center_pos = patch_center_pos + (torch.rand(patch_center_pos.shape,device=pdf.device)-0.5) #* pos_noise.to(pdf.device)
            
        #   should be +0.5, but that might overlook small saliency voxels
        #   patch_center_pos += 0.5
        patch_center_pos /= tls.tt(pdf.shape,dtype=torch.float32,device=pdf.device)[None,...]
        
    elif mode in ["from_patch_batch","from_patch"]:
    #else:
        if mode == "from_patch_batch":
            cmask = tls.tt(channel_mask[saliency_map["src_id"]])
            csel = saliency_map["channels"]
            channel_offset = (scale-1) * num_channels
            channels = cmask[csel]+channel_offset
            if valid_mask_id is not None:
                channels = torch.cat([channels,tls.tt(channel_mask[valid_mask_id])+channel_offset],dim=0)
            saliency_img = patches[:,channels,...]
        else: #"from_patch"
        
            #channels = saliency_map["channels"]
            #act_fun = saliency_map["act_fun"]
            #saliency_img = act_fun(patches[:,channels,...])
            
            smapping = saliency_map["saliency_mapping"]
            if valid_mask_id is not None:
                assert(type(patches)==list)
                saliency_img = torch.cat([smapping(patches[0],scale),patches[1]],dim=1)
            else:
                saliency_img = smapping(patches[:,channels,...],scale)
                
        
        weights = saliency_map["weights"] if "weights" in saliency_map else {"classes":1}
        pdf = compute_sample_pdf(saliency_img,
                                             patching_strategy="create_pdf",
                                             sampling=sampling,
                                             weights=weights,
                                             last_index_is_valid_mask=valid_mask_id is not None)
        
        
        indx = []
        for n in range(num_patches_per_scale):
            indx_ = list(torch.utils.data.WeightedRandomSampler(pdf[n,...].view(-1),1))
            indx += [indx_]
        
        if type(patches) != list:
        #if valid_mask_id is None:
            patch_size_t = tls.tt(patches.shape[2:])
        else:
            patch_size_t = tls.tt(patches[0].shape[2:])
           
            
        vox_ = tls.ind2sub(patch_size_t, tls.tt(indx))
        
        patch_center_pos = torch.stack(vox_,dim=-1)[:,0,:].to(dtype=torch.float32,device=pdf.device)
        
        if noise:
            patch_center_pos = patch_center_pos + (torch.rand(patch_center_pos.shape,device=pdf.device)-0.5) 

        #   should be +0.5, but that might overlook small saliency voxels         
        # patch_center_pos += 0.5
        patch_center_pos = patch_center_pos / tls.tt(patch_size_t,dtype=torch.float32,device=pdf.device)[None,...]
      
    else:
        raise NotImplementedError()
        
    return patch_center_pos







        
        

def sample_coordinates_step(
                           scale,
                           array_size_mu,
                           img_voxel_size,
                           A,
                           dev,
                           patch_size_t,
                           snap,
                           finest_patch_size_mu,
                           coarsest_patch_size_mu, 
                           rand_offsets_previous = None,
                           patch_size_mu_prev = None,
                           #sampler = "nested_patches",
                           scale_mode = "align_to_max",
                           #cover = 0.8,
                           num_patches_per_scale = 2,
                           num_scales = 1,
                           scale_space_mode = pw_settings.default_scale_space_mode,
                           #best_patch_resolution = None,   
                           patch_center_pos = None,
                           T_temp_2_world = None,
                           sample_as_parent_patch = False,
                           voxel_center_mode = None,
                           ):
    
    #tls.mm = torch.matmul
    dim = len(array_size_mu)
   
    #if sampler == "nested_patches":
    num_patches = num_patches_per_scale# * num_scales
    #else:
    #    raise NotImplementedError()
    
    
    scale_2_patch = torch.eye(dim+1).unsqueeze(0).repeat([num_patches,1,1]).to(dev)
    
    rand_offsets = torch.eye(dim+1).unsqueeze(0).repeat([num_patches,1,1]).to(dev)
    
    #patch_center = torch.eye(dim+1).unsqueeze(0).repeat([num_patches,1,1]).to(dev)
    A_rel_patch2patch = torch.eye(dim+1).unsqueeze(0).repeat([num_patches,1,1]).to(dev)
    
    
    
    #patch_ratio = patch_size_t / patch_size_t.amax()
    
    #if scale_mode == "align_to_max":
    #    coarsest_patch_size_mu = patch_ratio* torch.amax(array_size_mu).repeat([dim]) * cover
    #else:
    #    coarsest_patch_size_mu = patch_ratio* torch.amin(array_size_mu).repeat([dim]) * cover
    
    #if best_patch_resolution is None:
    #    best_patch_resolution = img_voxel_size
    #else:
    #    best_patch_resolution = tls.tt(best_patch_resolution).to(dev)
    
    #finest_patch_size_mu = patch_size_t * patch_ratio * best_patch_resolution
    
    #print(finest_patch_size_mu)
    #print(dev)
    finest_patch_size_mu_ = tls.tt(finest_patch_size_mu,device=dev,dtype=torch.float32) 
    coarsest_patch_size_mu_ = tls.tt(coarsest_patch_size_mu,device=dev,dtype=torch.float32)
    
    if type(scale_space_mode) == list:
        alpha = scale_space_mode[scale]
        
        if type(alpha) == torch.Tensor:
            patch_size_mu = alpha.to(device=dev)
        else:
            patch_size_mu = coarsest_patch_size_mu_*(1-alpha) + finest_patch_size_mu_*(alpha)
    
    elif scale_space_mode == "exp":
        if num_scales > 1:
            k = torch.log(finest_patch_size_mu_/coarsest_patch_size_mu_)/math.log(num_scales)
        else:
            k = torch.tensor(0)
        assert(k.amin()<=0)
    
        patch_size_mu = coarsest_patch_size_mu_*(scale+1)**k
        
    elif scale_space_mode == "lin":
        if num_scales > 1:
            alpha = scale/(num_scales-1)
        else:
            alpha = 1
    
        patch_size_mu = coarsest_patch_size_mu_*(1-alpha) + finest_patch_size_mu_*(alpha)
      #  print("patch_size_mu:",patch_size_mu)
    else:
        raise NotImplementedError()
        
        
    scale_2_patch[:,:dim,:dim] = torch.diag(patch_size_mu)[None,...].to(dev)
        
    if scale == 0 or sample_as_parent_patch:
        #offsets must be in rel coordinates [0,1]
        #but we snap them back into margins
        if patch_center_pos is not None:
            #print(array_size_mu.device)
            #print(patch_center_pos.device)
            #print(patch_size_mu.device)
            rand_offsets[...,-1,:dim] = array_size_mu * patch_center_pos  - patch_size_mu / 2.0
            if snap == "valid":
                max_offset_mu = array_size_mu - patch_size_mu
                for d in range(dim):
                    rand_offsets[...,-1,d] = torch.clamp(rand_offsets[...,-1,d],min=0,max=max_offset_mu[d])

        else:
            if snap == "valid":
                max_offset_mu = array_size_mu - patch_size_mu
                rand_offsets[...,-1,:dim] = \
                    torch.rand((num_patches_per_scale,dim),device=dev) * max_offset_mu 
                    
            elif snap == "center":
                max_offset_mu = array_size_mu 
                rand_offsets[...,-1,:dim] = \
                    torch.rand((num_patches_per_scale,dim),device=dev) * max_offset_mu  - patch_size_mu / 2.0
            else:
                raise NotImplementedError()
                
        #rand_offsets[...,-1,:] = torch.floor(rand_offsets[...,-1,:])#+0.5
        if voxel_center_mode is not None:
            rand_offsets[...,-1,voxel_center_mode] = torch.floor(rand_offsets[...,-1,voxel_center_mode])
        #tt = 1
    else:
        pass
        #assert(not torch.any(patch_size_mu>patch_size_mu_prev))
        

                
        max_offset_mu = patch_size_mu_prev - patch_size_mu
        
        #offsets must be in rel coordinates [0,1]
        #but we snap them back into the mother patch margins
        if patch_center_pos is not None:
            offsets = patch_center_pos * patch_size_mu_prev - patch_size_mu / 2.0
#                offsets = torch.clamp(offsets,min=0.0,max=max_offset_mu)
            zero = torch.zeros_like(max_offset_mu[None,:])
            offsets = torch.clamp(offsets,min=zero,max=max_offset_mu[None,:])
            
            rand_offsets[...,-1,:dim] =  rand_offsets_previous[...,-1,:dim] + \
                offsets
           # prev_offsets_world = tls.mm(rand_offsets_previous[...,None,-1,:],T_temp_2_world)
           # prev_offsets_world[:,0,:dim] += offsets
            
            #rand_offsets[...,-1,:dim] = tls.mm(prev_offsets_world[...,None,-1,:],T_temp_2_world.inverse())[:,0,:dim]

        #otherwise uniform sampling
        else:
            offsets = torch.rand((num_patches_per_scale,dim),device=dev) * max_offset_mu

            rand_offsets[...,-1,:dim] =  rand_offsets_previous[...,-1,:dim] + \
                offsets
                
        if voxel_center_mode is not None:
            rand_offsets[...,-1,voxel_center_mode] = torch.floor(rand_offsets[...,-1,voxel_center_mode])
            
        scale = torch.diag(torch.cat([patch_size_mu/patch_size_mu_prev,torch.ones([1],device=dev)]))[None,...]
        
        offset_rel = offsets/patch_size_mu[None,...]
        
        
        A_rel_patch2patch[:,-1,:dim] =  offset_rel
        
        A_rel_patch2patch = tls.mm(A_rel_patch2patch,scale)
        
        #print("blub")
        #TODO check if this is correct
        A_mu_2_torch = map_2_torch(torch.ones([dim]).to(device=dev))
        
        A_rel_patch2patch = tls.mm(A_rel_patch2patch,A_mu_2_torch)
        
        A = tls.mm(scale_2_patch,rand_offsets)
        return A, A_rel_patch2patch, rand_offsets, patch_size_mu  
        

   
            
    A = tls.mm(scale_2_patch,rand_offsets)
    
    return A, A_rel_patch2patch*0, rand_offsets, patch_size_mu        



def scatter_patches_old(patch_batch,
                    target_img,
                    accumulator,
                    #A_2_array,
                    grid_array,
                    mode="nearest",
                    #grid = None,
                    weights = "uniform"):
    
    #dim = A_2_array.shape[-1] - 1
    dim = len(grid_array.shape) - 2
    
    target_img_shape = tls.tt(target_img.shape[1:])
    patch_shape = tls.tt(patch_batch.shape[2:])
    
    num_batch_items = patch_batch.shape[0]
    num_patch_voxels = patch_shape.prod()
    
    n_channels = patch_batch.shape[1]
    #batch_size = tls.set_default(patch_batch,patch_batch.shape[0])
    
    #if grid is None:
    #    grid = tls.create_grid(patch_shape,device=target_img.device)
    
    #print(isinstance(weights,str))
    non_uniform_w = True
    if isinstance(weights,str):
        if weights == "uniform":
            non_uniform_w = False
    #if weights is None:
            weights_ = torch.ones((num_patch_voxels*num_batch_items).tolist(),device=target_img.device)
        elif weights == "cosine":
            grid = tls.create_grid(patch_shape,vmin=-1,vmax=1)
            weights_ = torch.clamp(torch.cos(torch.sqrt(torch.sum(grid**2,dim=-1))*math.pi/2).to(device=target_img.device),min=0.05)
            weights_ = weights_.unsqueeze(0).repeat((num_batch_items,)+(1,)*dim).view(-1)
        elif weights == "pyramid":
            grid = tls.create_grid(patch_shape,vmin=-1,vmax=1)
            #w = torch.clamp(1-torch.abs(grid).amax(dim=2),min=0.01)
            weights_ = torch.clamp((1-torch.abs(grid).amax(dim=-1)).to(device=target_img.device),min=0.05)
            weights_ = weights_.unsqueeze(0).repeat((num_batch_items,)+(1,)*dim).view(-1)
            
        else:
            raise NotImplementedError()
    else:
        weights_ = weights
        
        
    #print(weights_.shape)
    #grid_array = tls.mm_(grid,A_2_array)
    
    if mode == "nearest":
        
        grid_array_i = grid_array.round().type(torch.LongTensor)
#        grid_array_i = grid_array.ceil().type(torch.LongTensor)
        
        valid = grid_array_i<tls.unsqueeze(target_img_shape,dim+3)
        valid = torch.logical_and(valid,grid_array_i>-1)
        valid = torch.amin(valid, dim=-1)
        
        if dim == 2:
            indx = torch.sum(grid_array_i*tls.unsqueeze(tls.tt([target_img_shape[1],1]),dim+3),dim=-1)
        else:
            indx = torch.sum(grid_array_i*tls.unsqueeze(tls.tt([target_img_shape[1]*target_img_shape[2],target_img_shape[2],1]),dim+3),dim=-1)
            
       
        
        indx = indx[valid].to(device=target_img.device)
        
        valid = valid.view(-1)
            
        result_ = target_img.view(-1)
        channel_stride = target_img_shape.to(indx.device).prod()
        
        weights_valid = weights_[valid]
        
        for l in range(n_channels):
            src  = patch_batch[:,l,...].reshape((num_patch_voxels*num_batch_items).tolist())
            if non_uniform_w:
                result_.scatter_add_(0, indx+l*channel_stride, weights_valid*src[valid].to(device=result_.device))
            else:
                result_.scatter_add_(0, indx+l*channel_stride, src[valid].to(device=result_.device))
        
        
        acc_ = accumulator.view(-1)
        #acc_.scatter_add_(0, indx, weights_[valid])
        acc_.scatter_add_(0, indx, weights_valid)
        #accumulator.view(-1)[indx] += 1
        
    else:
        raise NotImplementedError()



def scatter_patches(patch_batch,
                    target_img,
                    accumulator,
                    #A_2_array,
                    grid_array,
                    mode="nearest",
                    #grid = None,
                    weights = "uniform"):
    
    
    #print(grid_array.shape)
    #print(patch_batch.shape)
    #patch_batch[...] = grid_array[:,None,...,0]
    
    #print(grid_array[0,:,5,5,0])
  #  tmask = torch.abs(grid_array[0,:,5,5,0]-59)<0.000001
  #  if tmask.any():
  #      print("WTF")
  #      print(patch_batch[0,2,tmask,:,:])
    
   # print("WHAAAT?")
   # print(weights)
   # print(patch_batch.shape)
    #print(patch_batch[0,:,:,5,5])
    #print(mode)
    
    #dim = A_2_array.shape[-1] - 1
    dim = len(grid_array.shape) - 2
    
    target_img_shape = tls.tt(target_img.shape[1:])
    patch_shape = tls.tt(patch_batch.shape[2:])
    
    num_batch_items = patch_batch.shape[0]
    num_patch_voxels = patch_shape.prod()
    
    n_channels = patch_batch.shape[1]
    #batch_size = tls.set_default(patch_batch,patch_batch.shape[0])
    
    #if grid is None:
    #    grid = tls.create_grid(patch_shape,device=target_img.device)
    
    #print(isinstance(weights,str))
    non_uniform_w = True
    if isinstance(weights,str):
        if weights == "uniform":
            non_uniform_w = False
    #if weights is None:
            weights_ = torch.ones((num_patch_voxels*num_batch_items).tolist(),device=target_img.device)
        elif weights == "cosine":
            grid = tls.create_grid(patch_shape,vmin=-1,vmax=1)
            weights_ = torch.clamp(torch.cos(torch.sqrt(torch.sum(grid**2,dim=-1))*math.pi/2).to(device=target_img.device),min=0.05)
            weights_ = weights_.unsqueeze(0).repeat((num_batch_items,)+(1,)*dim).view(-1)
        elif weights == "cosine_narrow":
            #grid = tls.create_grid(patch_shape,vmin=-1,vmax=1)
            grid = torch.clamp(tls.create_grid(patch_shape,vmin=-1,vmax=1),min=-0.5,max=0.5)
            #weights_ = torch.clamp(torch.cos(torch.sqrt(torch.sum(grid**2,dim=-1))*math.pi/(1/1.5)).to(device=target_img.device),min=0.05)
            weights_ = torch.clamp(torch.cos(torch.sqrt(torch.sum(grid**2,dim=-1))*math.pi).to(device=target_img.device),min=0.05)
            weights_ = weights_.unsqueeze(0).repeat((num_batch_items,)+(1,)*dim).view(-1)
        elif weights == "pyramid":
            grid = tls.create_grid(patch_shape,vmin=-1,vmax=1)
            #w = torch.clamp(1-torch.abs(grid).amax(dim=2),min=0.01)
            weights_ = torch.clamp((1-torch.abs(grid).amax(dim=-1)).to(device=target_img.device),min=0.05)

            #weights_ = weights_[None,...].repeat((num_batch_items,)+(1,)*dim).view(-1)
  #          print("weights_.shape :",weights_.shape)
            weights_ = weights_.unsqueeze(0).repeat((num_batch_items,)+(1,)*dim).view(-1)
 #           print("weights_.shape :",weights_.shape)
        else:
            raise NotImplementedError()
    else:
        weights_ = weights
        
        
#    print("weights_.shape :",weights_.shape)
   # for a in range(weights_.shape[0]):
   #     plt.imshow(weights_[a,...].cpu())
   #     plt.show()
    #grid_array = tls.mm_(grid,A_2_array)
    
    if mode == "nearest":
        
        dev = target_img.device
        grid_array_ = grid_array.to(device=dev)

        if grid_array_.device == "cpu":
        #if grid_array_.is_cpu:
            grid_array_i = grid_array_.round().type(torch.LongTensor)
        else:
            grid_array_i = grid_array_.round().type(torch.cuda.LongTensor)
#        grid_array_i = grid_array.ceil().type(torch.LongTensor)
        
        valid = grid_array_i<tls.unsqueeze(target_img_shape.to(device=dev),dim+3)
        valid = torch.logical_and(valid,grid_array_i>-1)
        valid = torch.amin(valid, dim=-1)
        
        #print("not valid",torch.logical_not(valid).sum())
        
        if dim == 2:
            indx = torch.sum(grid_array_i*tls.unsqueeze(tls.tt([target_img_shape[1],1],device=dev),dim+3),dim=-1)
        else:
            indx = torch.sum(grid_array_i*tls.unsqueeze(tls.tt([target_img_shape[1]*target_img_shape[2],target_img_shape[2],1],device=dev),dim+3),dim=-1)
            
       
        
        indx = indx[valid].to(device=target_img.device)
        
        valid = valid.view(-1)
            
        result_ = target_img.view(-1)
        channel_stride = target_img_shape.to(indx.device).prod()
        
        
        weights_valid = weights_[valid]

        #weights_valid = torch.rand(weights_valid.shape,device=weights_valid.device)
        
        #print("yo!")
        if False:
            #DEBUGGING
            accumulator[...] = 1
            for l in range(n_channels):
                src  = patch_batch[:,l,...].reshape((num_patch_voxels*num_batch_items).tolist())
                if non_uniform_w:
                    result_.scatter_(0, indx+l*channel_stride, weights_valid*src[valid].to(device=result_.device))
                else:
                   # print("yo")
                    result_.scatter_(0, indx+l*channel_stride, src[valid].to(device=result_.device))
            
        else:
            
            for l in range(n_channels):
                src  = patch_batch[:,l,...].reshape((num_patch_voxels*num_batch_items).tolist())
                if non_uniform_w:
                  #  print("non_uniform_w !!!!",weights_valid.amin(),"  ",weights_valid.amax())
 #                   print(weights_valid.amin(),"  ",weights_valid.amax())
  #                  print(weights_.amin(),"  ",weights_.amax())
#                    weights_valid[weights_valid<0.5] = 0
                    
                    result_.scatter_add_(0, indx+l*channel_stride, weights_valid*src[valid].to(device=result_.device))
                    #src_blub = src[valid].clone()
                    #src_blub[:] = 1
                    #result_.scatter_add_(0, indx+l*channel_stride, weights_valid*src_blub.to(device=result_.device))
                else:
                  #  print("uniform!! !!!!")
                    result_.scatter_add_(0, indx+l*channel_stride, src[valid].to(device=result_.device))
            
            
            acc_ = accumulator.view(-1)
            acc_.scatter_add_(0, indx, weights_valid)
        
    
    
    elif mode=="linear":
        
        dev = target_img.device
        
        
        #valid_shape = (target_img_shape - 1).to(device=dev)
        valid_shape = (target_img_shape).to(device=dev)
        
        grid_array_ = grid_array.to(device=dev)
        valid = grid_array_<(valid_shape[None,None,None,:])
        valid = torch.logical_and(valid,grid_array_>=0)
        valid = torch.amin(valid, dim=-1).view(-1)
        
        weights_valid = weights_[valid]
        
        num_vox = tls.tt(grid_array_.shape[:-1]).prod().cpu().item()
        grid_array_ = grid_array_.reshape([num_vox,dim])[valid,:]
        #grid_array_ = torch.minimum(grid_array.to(device=dev),valid_shape[None,None,None,:])
        #grid_array_ = torch.clamp(grid_array_,min=0)
        #grid_array_ = grid_array.to(device=dev)
        
        #grid_array_lu = torch.cat([grid_array_.floor(),grid_array_.ceil()],dim=-1)
        grid_array_ceil = torch.minimum(grid_array_.ceil(),valid_shape[None,:]-1)
     #   print("grid_array_ceil",grid_array_ceil.shape)
        grid_array_lu = torch.cat([grid_array_.floor(),grid_array_ceil],dim=-1)
        alpha_ = grid_array_lu[...,dim:] - grid_array_
        alpha =  torch.cat([alpha_,1.0-alpha_],dim=-1)
        
        #print(grid_array_lu.device
     #   target_img_shape_ = target_img_shape.to(dev)
        
        channel_stride = target_img_shape.to(dev).prod()
        result_ = target_img.view(-1)
        acc_ = accumulator.view(-1)
        
        s_indx = []
        
       
        for a in range(2):
            for b in range(2):
                if dim == 3:
                    for c in range(2):
                        s_indx += [[a*dim,b*dim+1,c*dim+2]]
                else:
                    s_indx += [[a*dim,b*dim+1]]
                    
        for s_x in s_indx:
            #print("!",grid_array_lu.device,"!",type(grid_array_lu.device))
            #print(dev)
            
            if tls.is_cpu(grid_array_lu):
            #if grid_array_lu.device == "cpu":
#            if grid_array_lu.is_cpu:
                #print("???????")
                coords_ =  grid_array_lu[...,s_x].type(torch.LongTensor)
            #    assert(grid_array_lu.is_cpu)
            else:
                coords_ =  grid_array_lu[...,s_x].type(torch.cuda.LongTensor)
             #   assert(not grid_array_lu.is_cpu)
            #print(coords_.device)
            #print(target_img_shape_.device)
            w_ =  alpha[...,s_x].prod(dim=-1)
            
            if dim == 2:
                indx = torch.sum(coords_*tls.unsqueeze(tls.tt([target_img_shape[1],1],device=dev),dim+3),dim=-1).view(-1)#.to(device=target_img.device)
            else:
                indx = torch.sum(coords_*tls.unsqueeze(tls.tt([target_img_shape[1]*target_img_shape[2],target_img_shape[2],1],device=dev),dim+3),dim=-1).view(-1)#.to(device=target_img.device)
               
            if non_uniform_w:
                w = w_.view(-1)*weights_valid#weights_
            else:
                w = w_.view(-1)

            for l in range(n_channels):
                src  = patch_batch[:,l,...].reshape((num_patch_voxels*num_batch_items).tolist())[valid]
                result_.scatter_add_(0, indx+l*channel_stride, w*src.to(device=result_.device))
                
            acc_.scatter_add_(0, indx, w)
    
    
    elif mode == "linear_":
        
        dev = target_img.device
        valid_shape = (target_img_shape - 1).to(device=dev)
        
        grid_array_ = torch.minimum(grid_array.to(device=dev),valid_shape[None,None,None,:])
        grid_array_ = torch.clamp(grid_array_,min=0)
        #grid_array_ = grid_array.to(device=dev)
        
        grid_array_lu = torch.cat([grid_array_.floor(),grid_array_.ceil()],dim=-1)
        alpha_ = grid_array_lu[...,dim:] - grid_array_
        alpha =  torch.cat([alpha_,1.0-alpha_],dim=-1)
        
        #print(grid_array_lu.device
     #   target_img_shape_ = target_img_shape.to(dev)
        
        channel_stride = target_img_shape.to(dev).prod()
        result_ = target_img.view(-1)
        acc_ = accumulator.view(-1)
        
        s_indx = []
        for a in range(2):
            for b in range(2):
                if dim == 3:
                    for c in range(2):
                        s_indx += [[a*dim,b*dim+1,c*dim+2]]
                else:
                    s_indx += [[a*dim,b*dim+1]]
                    
        for s_x in s_indx:
            #print(grid_array_lu.device)
            #print(dev)
            #f grid_array_lu.device == "cpu":
            if tls.is_cpu(grid_array_lu):
#            if grid_array_lu.is_cpu:
                #print("???????")
                coords_ =  grid_array_lu[...,s_x].type(torch.LongTensor)
            else:
                coords_ =  grid_array_lu[...,s_x].type(torch.cuda.LongTensor)
                
            #print(coords_.device)
            #print(target_img_shape_.device)
            w_ =  alpha[...,s_x].prod(dim=-1)
            
            if dim == 2:
                indx = torch.sum(coords_*tls.unsqueeze(tls.tt([target_img_shape[1],1],device=dev),dim+3),dim=-1).view(-1)#.to(device=target_img.device)
            else:
                indx = torch.sum(coords_*tls.unsqueeze(tls.tt([target_img_shape[1]*target_img_shape[2],target_img_shape[2],1],device=dev),dim+3),dim=-1).view(-1)#.to(device=target_img.device)
               
            if non_uniform_w:
                w = w_.view(-1)*weights_
            else:
                w = w_.view(-1)

            for l in range(n_channels):
                src  = patch_batch[:,l,...].reshape((num_patch_voxels*num_batch_items).tolist())
                result_.scatter_add_(0, indx+l*channel_stride, w*src.to(device=result_.device))
                
            acc_.scatter_add_(0, indx, w)
    
    
    elif mode == "linear_old":
    #elif mode == "linear":
        
        
        
        valid_shape = (target_img_shape - 1).to(device=target_img.device)
        grid_array_ = torch.minimum(grid_array,valid_shape[None,None,None,:])
        grid_array_ = torch.clamp(grid_array_,min=0)
        
        grid_array_lu = torch.cat([grid_array_.floor(),grid_array_.ceil()],dim=-1)
        #alpha_ = grid_array_lu[...,dim:] - grid_array_lu[...,:dim] 
        alpha_ = grid_array_lu[...,dim:] - grid_array_
        alpha =  torch.cat([alpha_,1.0-alpha_],dim=-1)
       # print(alpha.amin(),"  ",alpha.amax())

        tmp = None
        indx_list = []
        weights_list = []
        
        if dim == 2:
            for a in range(2):
                for b in range(2):
                    s_x = [a*dim,b*dim+1]
                    coords_ =  grid_array_lu[...,s_x].type(torch.LongTensor)
                    w_ =  alpha[...,s_x].prod(dim=-1)
                    
                    indx = torch.sum(coords_*tls.unsqueeze(tls.tt([target_img_shape[1],1]),dim+3),dim=-1)

                    indx_list += [indx.view(-1).to(device=target_img.device)]
                    if non_uniform_w:
                        weights_list += [w_.view(-1)*weights_]
                    else:
                        weights_list += [w_.view(-1)]
                    tmp = w_ if tmp is None else tmp+w_
                    
        if dim == 3:
            for a in range(2):
                for b in range(2):
                    for c in range(2):
                        s_x = [a*dim,b*dim+1,c*dim+2]
                        coords_ =  grid_array_lu[...,s_x].type(torch.LongTensor)
                        w_ =  alpha[...,s_x].prod(dim=-1)
                        
                        indx = torch.sum(coords_*tls.unsqueeze(tls.tt([target_img_shape[1]*target_img_shape[2],target_img_shape[2],1]),dim+3),dim=-1)
                        
                        indx_list += [indx.view(-1).to(device=target_img.device)]
                        #weights_list += [w_.view(-1)*weights_]
                        if non_uniform_w:
                            weights_list += [w_.view(-1)*weights_]
                        else:
                            weights_list += [w_.view(-1)]
                        tmp = w_ if tmp is None else tmp+w_
                
                    
        #indx = torch.cat(indx_list)
        #weights = torch.cat(weights_list)
        channel_stride = target_img_shape.to(indx.device).prod()
        result_ = target_img.view(-1)
        acc_ = accumulator.view(-1)

        
        for indx,weights in zip(indx_list,weights_list):
            for l in range(n_channels):
                src  = patch_batch[:,l,...].reshape((num_patch_voxels*num_batch_items).tolist())
               # print(indx.device)
               # print(weights.device)
              #  print(src.device)
                
                result_.scatter_add_(0, indx+l*channel_stride, weights*src.to(device=result_.device))
            acc_.scatter_add_(0, indx, weights)
            
       # print(tmp.amin(),"  ",tmp.amax())
        #1
    else:
        raise NotImplementedError()


def gather_patches(img,
                   grid_torch,
                   padding_mode="border",
                   mode="bilinear"):
    
    dim = len(img.shape) - 1
    in_shape = (1,)+(grid_torch.shape[0]*grid_torch.shape[1],) + tuple(grid_torch.shape[2:-1])+(dim,)
    out_shape = (grid_torch.shape[0],)+ tuple(grid_torch.shape[1:-1])

    #align_corners : (torch.nn.functional.interpolate)
    #If set to True, the input and output tensors are 
    #aligned by the center points of their corner pixels, 
    #preserving the values at the corner pixels. 
    #If set to False, the input and output tensors are 
    #aligned by the corner points of their corner pixels
    
    align_corners = True
    #if mode is None:
        #mode = "bilinear" #if dim == 2 else "trilinear"
    if img.shape[0] == 1:
        patches = torch.nn.functional.grid_sample(
                          img[None,...],
                          grid_torch[...,:dim].reshape(in_shape),
                          mode = mode,
                          padding_mode = padding_mode,
                          align_corners=align_corners).reshape(out_shape)[:,None,...]
    else:
        p_shape = [grid_torch.shape[0],img.shape[0]] + list(grid_torch.shape[1:-1])
    
        
        patches = torch.zeros(p_shape,device=img.device)
        for l in range(img.shape[0]):
            patches[:,l,...] = torch.nn.functional.grid_sample(
                              img[None,None,l,...],
                              grid_torch[...,:dim].reshape(in_shape),
                              mode = mode,
                              padding_mode = padding_mode,
                              align_corners=align_corners).reshape(out_shape)
                              #align_corners=align_corners).reshape(out_shape)
            
    
    return patches





def map_2_torch(extents,dtype=torch.float32,fake_thickness = False):
    dim = extents.shape[0]
    #dim = len(extents.shape)
    assert(dim>1)
    
    #thin = (extents<1)
    #thin_inv = torch.logical_not(thin)
    
    if fake_thickness:
        extents_ = torch.clamp(extents.clone(),min=2)
    else:
        extents_ = extents
#    extents_[thin] = 0
    
    dev = extents.device
    T = torch.eye(dim+1).to(dtype=dtype)
    
    #T[:dim,:dim] = torch.diag(thin_inv*2.0/(extents_.to(dtype=dtype))).flip(dims=(1,))
    T[:dim,:dim] = torch.diag(2.0/(extents_.to(dtype=dtype))).flip(dims=(1,))
    
    #T[:dim,:dim] = torch.diag(2.0/(extents-0.5)).flip(dims=(1,))
    #T[:dim,:dim] = torch.diag(2.0/(extents-1.0)).flip(dims=(1,))
    T[-1,:] = tls.tt((-1,)*dim+(1,))
   # print(T)
    #print(thin)
    #thin = thin.flip(dims=(0,))
    #T[-1,:dim][thin] = 0
    return T[None,...].to(dev)





def world_2_array(shape,affine,dev="cpu"):
    
    if len(affine.shape)==3:
        dim = affine.shape[1] - 1
        array_size = tls.tt(shape).to(dev)
        src_trafo = affine.to(dev)
        A_array_2_world = src_trafo.to(dev)
        
        
        #A_world_2_array = torch.inverse(A_array_2_world)
        
        #A_array_boundary = torch.eye(dim+1).to(device=dev)#.unsqueeze(0)
        #A_array_boundary[:dim,:dim] = torch.diag((array_size-1)/(1.0*array_size))
        #A_array_boundary = A_array_boundary.unsqueeze(0)
        #A_world_2_array = tls.mm(A_world_2_array,A_array_boundary)
        
        #A_array_2_torch = map_2_torch(array_size-1)
        
        
        A_array_boundary = torch.eye(dim+1).to(device=dev)
        A_array_boundary[:dim,:dim] = torch.diag((array_size-1)/(1.0*array_size))
        A_array_boundary[-1,:dim] = 0.5
        
        A_array_2_world = tls.mm(A_array_boundary,A_array_2_world)
        #A_world_2_array = tls.mm(A_world_2_array,A_array_boundary)
        
        A_world_2_array = torch.inverse(A_array_2_world)
        
        #A_array_2_torch = map_2_torch(array_size-1)
        A_array_2_torch = map_2_torch(array_size-1)
        
        assert(False)
        #print("UAHHH")
        
        return A_world_2_array, A_array_2_torch
    
    if True:
        dim = affine.shape[0] - 1
        array_size = tls.tt(shape).to(dev)
        
        src_trafo = affine.to(dev)
        
        A_array_2_world = src_trafo[None,...].to(dev)
        
        #A_world_2_array = torch.inverse(A_array_2_world)
        
        A_array_boundary = torch.eye(dim+1).to(device=dev)
        if tls.PW_NEW_ARRAY_MAP:
            A_array_2_world = tls.mm(A_array_boundary,A_array_2_world)
            
            A_world_2_array = torch.inverse(A_array_2_world)
            
            #print("yupp")
            A_array_2_torch = map_2_torch(array_size-1,fake_thickness=True)
            #A_array_2_torch = map_2_torch(torch.clamp(array_size-1,min=2))
            
            
        else:
            A_array_boundary[:dim,:dim] = torch.diag((array_size-1)/(1.0*array_size))
            A_array_boundary[-1,:dim] = 0.5
        
            A_array_2_world = tls.mm(A_array_boundary,A_array_2_world)
            #A_world_2_array = tls.mm(A_world_2_array,A_array_boundary)
            
            A_world_2_array = torch.inverse(A_array_2_world)
            
            A_array_2_torch = map_2_torch(array_size-1)
            #A_array_2_torch = map_2_torch(array_size)
        
            
    
    
        return A_world_2_array, A_array_2_torch
    
    if False:
        dim = affine.shape[0] - 1
        array_size = tls.tt(shape).to(dev)
        
        src_trafo = affine.to(dev,dtype=torch.float64)
        
        A_array_2_world = src_trafo[None,...].to(dev)
        
        A_world_2_array = torch.inverse(A_array_2_world)
        
        #A_array_2_torch = map_2_torch(array_size)
        
       # return A_world_2_array, A_array_2_torch
        
        A_array_boundary = torch.eye(dim+1).to(device=dev,dtype=torch.float64)
        
        A_array_boundary[:dim,:dim] = torch.diag((array_size-1)/(1.0*array_size))
        #A_array_boundary[-1,:dim] = 0.5
        A_world_2_array = tls.mm(A_world_2_array,A_array_boundary)
        
        A_array_2_torch = map_2_torch(array_size-1,dtype=torch.float64)
        
        
        
        return A_world_2_array, A_array_2_torch
    
    if False:
        dim = affine.shape[0] - 1
        array_size = tls.tt(shape).to(dev)
        
        src_trafo = affine.to(dev)
        
        A_array_2_world = src_trafo[None,...].to(dev)
        
        A_world_2_array = torch.inverse(A_array_2_world)
        
        A_array_boundary = torch.eye(dim+1).to(device=dev)
        
        
        A_array_boundary[:dim,:dim] = torch.diag((array_size-1)/(1.0*array_size))
        A_world_2_array = tls.mm(A_world_2_array,A_array_boundary)
        
        A_array_2_torch = map_2_torch(array_size-1)
        
        
        return A_world_2_array, A_array_2_torch

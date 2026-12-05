import time
import numpy as np
import random
import math
import json
import torch
from datetime import datetime
import os
import matplotlib.pyplot as plt
from . import patching as pch
import nibabel as nib
from .settings import pw_settings 
import sys

PW_NEW_ARRAY_MAP = True
PW_DEBUG = None
PW_DEBUG_LIST_AVAIL = [ "DEFAULT",
                        "ITENSITY_AUG",
                        "SAMPLING",
                        ]
PW_DEBUG_LIST = ["DEFAULT"]

PW_DEBUG_DATA_AVAIL = {"SAMPLING_MAP":-1}
PW_DEBUG_DATA = {}




mm_ = lambda x,A : torch.matmul(x, A[...,None,:A.shape[-1]-1,:A.shape[-1]-1]) + A[...,None,None,-1,:A.shape[-1]-1] if A.shape[-1]==3 else torch.matmul(x, A[...,None,None,:A.shape[-1]-1,:A.shape[-1]-1]) + A[...,None,None,None,-1,:A.shape[-1]-1]

# Matrix vector products Ax (for 2D and 3D affine matrices A) 

#Affine matrix multiplication with translation. coordiante dimension is last 
mm_At_l2l = mm_
#Affine matrix multiplication without translation. Input coordiante dimension is channel, output is last
mm_A_c2l = lambda x,A : torch.einsum('bkij,bikl->bijl', x, A[...,None,:,:]) if A.shape[-1]==2 else  torch.einsum('bkaij,baikl->baijl', x, A[...,None,None,:,:])
#Affine matrix multiplication with translation. Input coordiante dimension is channel, output is last
mm_At_c2l = lambda x,A : torch.einsum('bkij,bikl->bijl', x, A[...,None,:A.shape[-1]-1,:A.shape[-1]-1]) + A[...,None,None,-1,:A.shape[-1]-1] if A.shape[-1]==3 else  torch.einsum('bkaij,baikl->baijl', x, A[...,None,None,:A.shape[-1]-1,:A.shape[-1]-1]) + A[...,None,None,None,-1,:A.shape[-1]-1]
#Affine matrix multiplication without translation. Coordiante dimension is channel
mm_A_c2c = lambda x,A : torch.einsum('bkij,bikl->blij', x, A[...,None,:,:])  if A.shape[-1]==2 else torch.einsum('bkaij,baikl->blaij', x, A[...,None,None,:,:])
#Affine matrix multiplication with translation. Coordiante dimension is channel
mm_At_c2c = lambda x,A : torch.einsum('bkij,bikl->blij', x, A[...,None,:A.shape[-1]-1,:A.shape[-1]-1]) + A[...,-1,:A.shape[-1]-1,None,None] if A.shape[-1]==3  else torch.einsum('bkaij,baikl->blaij', x, A[...,None,None,:A.shape[-1]-1,:A.shape[-1]-1]) + A[...,-1,:A.shape[-1]-1,None,None,None]
#
mm_At_l2c = lambda x,A : torch.einsum('bijk,bikl->blij', x, A[...,None,:A.shape[-1]-1,:A.shape[-1]-1]) + A[...,-1,:A.shape[-1]-1,None,None] if A.shape[-1]==3  else torch.einsum('baijk,baikl->blaij', x, A[...,None,None,:A.shape[-1]-1,:A.shape[-1]-1]) + A[...,-1,:A.shape[-1]-1,None,None,None]
mm_A_l2c = lambda x,A : torch.einsum('bijk,bikl->blij', x, A[...,None,:,:])  if A.shape[-1]==2  else torch.einsum('baijk,baikl->blaij', x, A[...,None,None,:,:]) 


mm = torch.matmul



    

def is_cpu(tensor):
    return (tensor.device.type == "cpu")
#    if type(tensor.device)=="str":
#        return tensor.device == "cpu"
#    else:
#        return tensor.is_cpu

def get_device_name():
    if torch.cuda.is_available():
        dev_id = torch.cuda.current_device()
        return torch.cuda.get_device_name(dev_id)
    else:
        return "none"

def standard2torch(dim,device):
    T = torch.eye(dim+1)
    T[:dim,:dim] = torch.diag(2.0/tt((1.,)*dim)).flip(dims=(1,))
    T[-1,:] = tt((-1,)*dim+(1,))
    return T.to(device=device)

def perm_inv(pindx):
    li = len(pindx)
    pindx_inv = list(range(li))
    for a in range(li):
        pindx_inv[pindx[a]] = a
    return pindx_inv

def rescale_img(img_pw,new_img_voxel_size, mode = 'trilinear'):
   
    device = img_pw.tensor.device
    scale_factor = img_pw.img_voxel_size/tt(new_img_voxel_size,device=device)
    
    if torch.any(scale_factor!=1):
        img_scaled = torch.nn.functional.interpolate(img_pw.tensor[None,...],
                                                     scale_factor=scale_factor.tolist(),
                                                     mode=mode)[0,...]
        scale_mat = torch.eye(4)
        scale_mat[:3,:3] = torch.diag(1./scale_factor).to(device)
        affine = img_pw.affine
        affine_new = affine.clone()
        #affine_new = torch.mm(affine,scale_mat)
        affine_new[:3,:3] = torch.mm(affine_new[:3,:3],scale_mat[:3,:3])
        return pch.pw_img(img_scaled, affine_new)
        #print("skipping")
    return img_pw


def reslice(src_pw_img,
            ref_shape,
            ref_affine,
            padding_mode="border",
            mode="bilinear"
           ):
        dev = src_pw_img.tensor.device

        ref_shape_ = tt(ref_shape,device=dev)
        ref_affine_ = tt(ref_affine,device=dev)
        ref_world_2_array, ref_array_2_torch = pch.world_2_array(ref_shape_,ref_affine_,dev=dev)
        ref_array_2_world = ref_world_2_array.inverse()
        
        if PW_NEW_ARRAY_MAP:
            grid_ = create_grid(ref_shape_,device=dev)*(ref_shape_[None,None,None,:]-1)
        else:
            grid_ = create_grid(ref_shape_,device=dev)*(ref_shape_[None,None,None,:])
        
        coordinates_W = mm_At_l2l(grid_[None,...],ref_array_2_world)
      
        interp_mat = torch.inverse(src_pw_img.affine)
        T = pch.map_2_torch(src_pw_img.array_size-1).to(dev)
        interp_mat = mm(interp_mat,T)
       
        grid_torch = mm_At_l2l(coordinates_W,interp_mat)
        
        return pch.gather_patches(src_pw_img.tensor,grid_torch,padding_mode=padding_mode,mode=mode)[0,...]

def write_warp_torch2ants(  warp_torch,
                            move_shape,
                            move_affine,
                            target_shape,
                            target_affine,
                            fn="",
                            ):
    T_w2a, T_a2t = pch.world_2_array(tt(move_shape),
                                     move_affine.to(dtype=torch.float32))

    T_t2w = mm(T_a2t.inverse(),T_w2a.inverse())
    warp_world = mm_At_l2l(warp_torch,T_t2w)
    
    
    #shape = img_target.shape
    grid = create_grid(target_shape) * (tt(target_shape)[None,None,None,:]-1)
    grid = mm_At_l2l(grid,target_affine.to(dtype=torch.float32))
    
    grid_diff = -(warp_world[0,...]-grid )[...,None,:]
    grid_diff[...,2] *= -1
    
    if fn=="":
        return grid_diff
    
    affine = target_affine.transpose(1,0).cpu().numpy()
    new_image = nib.Nifti1Image(grid_diff.numpy(), affine=affine)
    new_hdr = new_image.header
    new_hdr["intent_code"] = 1007
    new_hdr.set_qform(affine, code=2)
    new_hdr.set_sform(affine, code=1)
    new_hdr["xyzt_units"] = 2
    
    nib.save(new_image,fn) 

def warp_ants2torch(    warp_ants,
                        move_shape,
                        move_affine,
                        target_shape,
                        target_affine,
                        coordinates="torch",
                        mask = None,
                        ):
    T_w2a, T_a2t = pch.world_2_array(tt(move_shape),
                                     move_affine.to(dtype=torch.float32))
    #print(T_w2a)
 #   print(T_a2t)

    grid = create_grid(target_shape) * (tt(target_shape)[None,None,None,:]-1)
    grid = mm_At_l2l(grid,target_affine.to(dtype=torch.float32))

    warp_ants_ = warp_ants.clone()
    warp_ants_[...,2] *= -1
    
    if mask is not None:
        warp_ants_[...,mask] = 0
        
    warp_world = warp_ants_[...,0,:] - grid
    warp_world  *= -1
 
    if coordinates == "torch":
        T_t2w = mm(T_a2t.inverse(),T_w2a.inverse())
        return mm_At_l2l(warp_world,T_t2w.inverse())
        
    elif coordinates == "array":
        
        return mm_At_l2l(warp_world,T_w2a)
        
    else:
        raise NotImplementedError()
    #return warp_torch


def my_mat_exp(t,k):
    if pw_settings.default_matrix_exp != "workaround":
        assert(pw_settings.default_matrix_exp=="pytorch")
      #  print("pytorch")
        return torch.matrix_exp(t)
    dim = t.shape[-1]
    dev = t.device
    I = torch.eye(dim).to(device=dev)
    I = I[None,None,None,None,...] if dim == 3 else I[None,None,None,...]
    assert(k>0)
    A = I + t/k
    return torch.matrix_power(A,k)
    #A_ = A.clone()
    #for i in range(1,k):
    #    A_ = mm(A_,A)
    #return A_


def my_mat_exp_2_old(t,k):
    assert(False)
    dim = t.shape[-1]
    dev = t.device
    I = torch.eye(dim).to(device=dev)
    I = I[None,None,None,None,...] if dim == 3 else I[None,None,None,...]
    assert(k>1)
    A = t.clone()
    A_ = I.clone() + A
    k_ = 1.
    for i in range(2,k):
        k_*=i
        A = mm(A,t)
        A_ += A/k_
    return A_


    
def get_axis_flips_general(affine):
    # Determine if matrix is 2D or 3D based on shape
    dim = affine.shape[0] - 1

    # Normalize to remove scaling/shearing
    norm_affine = affine[:dim, :dim] / torch.norm(affine[:dim, :dim], dim=0)
    
    axis_flips = torch.empty(dim).to(device=affine.device)
    
    if dim == 2:
        # For 2D just check the determinant of the normalized matrix itself
        det = torch.linalg.det(norm_affine)
        axis_flips[:] = -1 if det < 0 else 1
    else:
        # For 3D calculate determinant of 2x2 submatrices
        for i in range(dim):
            sub_matrix = torch.cat((norm_affine[:i, :] if i > 0 else torch.empty(0, dim), 
                                    norm_affine[i+1:, :]), dim=0)  # Remove i-th row
            sub_matrix = torch.cat((sub_matrix[:, :i] if i > 0 else torch.empty(dim-1, 0), 
                                    sub_matrix[:, i+1:]), dim=1)  # Remove i-th column
            #print(sub_matrix)
            det = torch.linalg.det(sub_matrix)
            axis_flips[i] = -1 if det < 0 else 1

    return axis_flips




def get_ref_system(array_size,affine,re_center=False,ref_voxel_size=None):
        dim = affine.shape[0] - 1
        dev = affine.device
        
        if ref_voxel_size is None:
            ref_voxel_size_ = torch.norm(affine[:dim,:dim],dim=(0))
        else:
            ref_voxel_size_  = ref_voxel_size.to(dev)
        
        ref_affine = torch.eye(dim+1).to(device=dev)
        ref_affine[:dim,:dim] = torch.diag_embed(ref_voxel_size_).to(dev)

        if re_center:
            
            
            #ref_array_size_mu = mm(array_size.to(dtype=torch.float32),affine[:dim,:dim]).abs()
            if PW_NEW_ARRAY_MAP:
                ref_array_size_mu = mm(array_size.to(dtype=torch.float32) - 1,affine[:dim,:dim]).abs()
            else:
                ref_array_size_mu = mm(array_size.to(dtype=torch.float32),affine[:dim,:dim]).abs()
                
            ref_affine[-1,:dim] = -ref_array_size_mu / 2
        else:
            
            #bb = array_size.to(dtype=torch.float32,device=dev)[None,None,...]
            if PW_NEW_ARRAY_MAP:
                bb = array_size.to(dtype=torch.float32,device=dev)[None,None,...] - 1
            else:
                bb = array_size.to(dtype=torch.float32,device=dev)[None,None,...]
            
            bb_min = torch.zeros_like(bb)
            bb_min[:] = torch.inf
            bb_max = torch.zeros_like(bb)
            bb_max[:] = -torch.inf
            
            bb = torch.cat([0*bb,bb],dim=0)
           # print(bb.shape)
            
            if dim == 3:
                for i1 in range(2):
                    for i2 in range(2):
                        for i3 in range(2):
                            
                            tmp = tt([bb[i1,:,0],bb[i2,:,1],bb[i3,:,2]],device=dev)
                            tmp =  mm_At_l2l(tmp[None,:],affine[None,:,:])[0,0,:,0,:]
                            bb_max = torch.maximum(bb_max,tmp)
                            bb_min = torch.minimum(bb_min,tmp)
            elif dim == 2:
                for i1 in range(2):
                    for i2 in range(2):
                            tmp = tt([bb[i1,:,0],bb[i2,:,1]],device=dev)
                            tmp =  mm_At_l2l(tmp[None,:],affine[None,:,:])[0,:,0,:]
                            bb_max = torch.maximum(bb_max,tmp)
                            bb_min = torch.minimum(bb_min,tmp)
                            
            array_edges = torch.cat([bb_min,bb_max],dim=0)[:,0,:]
            offset = array_edges.amin(dim=0)
            ref_array_size_mu = array_edges.amax(dim=0) - array_edges.amin(dim=0)
            ref_affine[-1,:dim] = offset
                

        if PW_NEW_ARRAY_MAP:
            ref_array_size = (ref_array_size_mu/ref_voxel_size_).round().to(torch.long) + 1
        else:
            ref_array_size = (ref_array_size_mu/ref_voxel_size_).round().to(torch.long)
            

        return ref_array_size, ref_array_size_mu, ref_voxel_size_, ref_affine



def create_grid(size_t,vmin=0.0,vmax=1.0,device="cpu",cartesian=True,cat_tail=True,dtype=torch.float32):
    
    dim = len(size_t)
    dx = torch.linspace(vmin,vmax,size_t[0]).to(device=device,dtype=dtype)
    dy = torch.linspace(vmin,vmax,size_t[1]).to(device=device,dtype=dtype)

    
    if dim == 2:
        grid_x , grid_y = torch.meshgrid(dx, dy, indexing="ij")
        grid = torch.stack([grid_x , grid_y] + 
                            [] if cartesian else [torch.ones_like(grid_x)],dim=2 if cat_tail else 0)
    else:
        dz = torch.linspace(vmin,vmax,size_t[2]).to(device=device,dtype=dtype)
        grid_x , grid_y , grid_z = torch.meshgrid(dx, dy, dz, indexing="ij")
        grid = torch.stack([grid_x , grid_y, grid_z] +
                            [] if cartesian else  [torch.ones_like(grid_x)],dim=3 if cat_tail else 0)
    return grid


def crop_img(img,affine,threshold = 0,bb=None):
    dim = len(img.shape) - 1
    mask = img[0,...].abs() > threshold
    img_voxel_size = torch.norm(affine[:dim,:dim],dim=(0))

    if bb is None:
        bb_l = []
        bb_r = []
        for d in range(3):
            dims = [a for a in range(3) if a != d]
            m = mask.amax(dim=dims)#.shape
            where = torch.where(m>0)[0]
           # print(where)
           # if len(where):
            bb_l += [where[0]]
            bb_r += [where.flip(dims=(0,))[0]+1]
    else:
        bb_l = bb[0]
        bb_r = bb[1]
            
    new_img =img[:,bb_l[0]:bb_r[0],bb_l[1]:bb_r[1],bb_l[2]:bb_r[2]]

    #offset = img_voxel_size * tt(bb_l,device=img_voxel_size.device)
    offset = mm(tt(bb_l,device=img_voxel_size.device,dtype=torch.float32),affine[:dim,:dim])
    
    new_affine = affine.clone()
    new_affine[-1,:dim] += offset
    #new_affine[-1,:dim] -= offset
    
    return new_img, new_affine, [bb_l,bb_r]
    
def pad_img(img,affine,pad):
    dim = len(img.shape) - 1
    img_voxel_size = torch.norm(affine[:dim,:dim],dim=(0))

    shape = img.shape
    new_img = torch.zeros([shape[0],
                            shape[1]+pad[0][0]+pad[0][1],
                            shape[2]+pad[1][0]+pad[1][1],
                            shape[3]+pad[2][0]+pad[2][1],
                          ])
    new_img[:,
            pad[0][0]:pad[0][0]+shape[1],
            pad[1][0]:pad[1][0]+shape[2],
            pad[2][0]:pad[2][0]+shape[3]] = img

    bb_l = [-pad[0][0],-pad[1][0],-pad[2][0]]
    offset = mm(tt(bb_l,device=img_voxel_size.device,dtype=torch.float32),affine[:dim,:dim])
    
    new_affine = affine.clone()
    new_affine[-1,:dim] += offset
    
    return new_img, new_affine

def image_2_tt(img):
    shape = img.shape
    if len(shape) == 2:
        t = tt(img,dtype=torch.float32)[None,None,...]
    else:
        assert(len(shape) == 3)
        assert(shape[2] in [3,4])
        t = tt(img,dtype=torch.float32)
        t = torch.permute(t,[2,0,1])[None,]
    return t


def unsqueeze(t,target_dims):
    t_ = t.clone()
    while len(t_.shape) < target_dims: 
        t_.unsqueeze_(0)
    return t_

def unsqueeze_(t,target_dims):
    while len(t.shape) < target_dims: 
        t.unsqueeze_(0)
    return t


def time_embedding(timesteps,embedding_dim,max_period=10000):
# Time embeding using frequency encoding based on code from
#https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/nn.py#L90

        device = timesteps.device
        half_dim = embedding_dim // 2
        assert(half_dim>1)
        frequencies = torch.exp(
                -math.log(max_period) / (half_dim-1)
                * torch.arange(half_dim,device=device) 
        )
        embedding = timesteps[...,None] * frequencies[None,...]
        embedding = torch.cat((
            torch.sin(embedding),
            torch.cos(embedding)), axis=-1)
        return embedding  
    
    
def gauss(w_size,sigma=None,norm="sum"):
    dim = len(w_size)
    if sigma is None:
        sigma = np.array(w_size)/2.0
    if dim == 2:
        dx = torch.arange(0,w_size[0])
        dy = torch.arange(0,w_size[1])
        XX,YY = torch.meshgrid(dx, dy, indexing="ij")
        XX = (XX - (w_size[0]//2)).float()
        YY = (YY - (w_size[1]//2)).float()        
        g_filt  = torch.exp(-(XX**2/sigma[0]**2+YY**2/sigma[1]**2))
    if dim == 3:
        dx = torch.arange(0,w_size[0])
        dy = torch.arange(0,w_size[1])
        dz = torch.arange(0,w_size[2])
        XX , YY, ZZ= torch.meshgrid(dx, dy , dz, indexing="ij")
        XX = (XX - (w_size[0]//2)).float()
        YY = (YY - (w_size[1]//2)).float()        
        ZZ = (ZZ - (w_size[2]//2)).float()        
        g_filt  = torch.exp(-(XX**2/sigma[0]**2+YY**2/sigma[1]**2+ZZ**2/sigma[2]**2))
    
    if norm == "sum":
        g_filt  /= torch.sum(g_filt)
    if norm == "max":
        g_filt  /= torch.max(g_filt)
    
    return g_filt    


def lanczos(w_size, a=3, norm="sum"):
    def sinc(x):
        return torch.where(x != 0, torch.sin(np.pi * x) / (np.pi * x), torch.tensor(1.))

    dim = len(w_size)
    l_filt = None

    if dim == 2:
        dx = torch.arange(0, w_size[0])
        dy = torch.arange(0, w_size[1])
        XX, YY = torch.meshgrid(dx, dy, indexing="ij")
        XX = (XX - (w_size[0] // 2)).float()
        YY = (YY - (w_size[1] // 2)).float()
        l_filt = sinc(XX / a) * sinc(YY / a)

    elif dim == 3:
        dx = torch.arange(0, w_size[0])
        dy = torch.arange(0, w_size[1])
        dz = torch.arange(0, w_size[2])
        XX, YY, ZZ = torch.meshgrid(dx, dy, dz, indexing="ij")
        XX = (XX - (w_size[0] // 2)).float()
        YY = (YY - (w_size[1] // 2)).float()
        ZZ = (ZZ - (w_size[2] // 2)).float()
        l_filt = sinc(XX / a) * sinc(YY / a) * sinc(ZZ / a)

    l_filt = torch.where(torch.abs(XX) < a, l_filt, torch.tensor(0.))
    if dim == 3:
        l_filt = torch.where(torch.abs(YY) < a, l_filt, torch.tensor(0.))
        l_filt = torch.where(torch.abs(ZZ) < a, l_filt, torch.tensor(0.))

    if norm == "sum":
        l_filt /= torch.sum(l_filt)
    if norm == "max":
        l_filt /= torch.max(l_filt)

    return l_filt

def g_kernel(dim=2,w_size=3,sigma=1):
    if dim==1:
        dx = torch.arange(0,w_size)
        XX = torch.meshgrid(dx, indexing="ij")
        XX = (XX[0] - (w_size//2)).float()
        g_filt  = torch.exp(-(XX**2)/sigma**2)
        g_filt  /= torch.sum(g_filt)
        return g_filt
    if dim==2:
        
        dx = torch.arange(0,w_size)
        YY, XX = torch.meshgrid(dx, dx, indexing="ij")
        XX = (XX - (w_size//2)).float()
        YY = (YY - (w_size//2)).float()
        
        g_filt  = torch.exp(-(XX**2+YY**2)/sigma**2)
        g_filt  /= torch.sum(g_filt)
        return g_filt
    if dim==3:
        dx = torch.arange(0,w_size)
        ZZ, YY, XX = torch.meshgrid(dx, dx, dx, indexing="ij")
        XX = (XX - (w_size//2)).float()
        YY = (YY - (w_size//2)).float()
        ZZ = (ZZ - (w_size//2)).float()
        
        g_filt  = torch.exp(-(XX**2+YY**2+ZZ**2)/sigma**2)
        g_filt  /= torch.sum(g_filt)
        return g_filt


def pw_debug(log,ptype="DEFAULT"):
    if (PW_DEBUG is not None) and (ptype in PW_DEBUG_LIST):
        now = datetime.now()
        date_time = now.strftime("%Y.%m.%d|%H:%M:%S") 
        hs = open(PW_DEBUG,"a")
        hs.write("{}#{}\n".format(date_time,log))
        hs.close() 

class cnt():
    pass

def rgb2gray(img):
       return np.minimum((0.2989 * img[...,0] + 0.5870 * img[...,1] + 0.1140 * img[...,2]).round(),255)[:,:,np.newaxis]
       

def to(param,dtype=tuple):
    if param is not None:
        if dtype == tuple:
            if type(param).__name__ in ["ndarray"]:
                param_ = [a.item() for a in param]
                param_ = dtype(param_)
                return param_
            elif type(param) in [tuple,list]:
                param_ = [(a.item() if type(a).__module__ == 'numpy' else a)  for a in param]
                param_ = dtype(param_)
                return param_
                

    return param

def set_default(var,value):
    return value if var is None else var

def string2fun(f):
    return eval(f) if type(f) == str else f

def get_n_parameters(model,trainable=True):
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable))



def isnotebook():
    try:
        shell = get_ipython().__class__.__name__
        if shell == 'ZMQInteractiveShell':
            return True   # Jupyter notebook or qtconsole
        elif shell == 'TerminalInteractiveShell':
            return False  # Terminal running IPython
        elif shell == 'SpyderShell':
            return False  # Terminal running IPython
        else:
            return False  # Other type (?)
    except NameError:
        return False      # Probably standard Python interpreter
    


#%%
def im_grad(t,padding='valid'):
    dim = len(t.shape)-2
    k = torch.tensor([-1,1],device=t.device)
    if dim == 3:
        g = torch.zeros([3,1,2,2,2],device=t.device)
        g[0,0,:,0,0] = k
        g[1,0,0,:,0] = k
        g[2,0,0,0,:] = k
        return torch.nn.functional.conv3d(t,g,padding=padding)
    else:
        g = torch.zeros([2,1,2,2],device=t.device)
        g[0,0,:,0] = k
        g[1,0,0,:] = k
        return torch.nn.functional.conv2d(t,g,padding=padding)
        
#%%

def unravel_index(
    indices,# should be a torch.LongTensor,
    shape,
):

    shape = torch.tensor(shape)
    assert(torch.all(indices<shape.prod()))
    coord = torch.zeros(indices.size() + shape.size(), dtype=int)

    for i, dim in enumerate(reversed(shape)):
        coord[..., i] = indices % dim
        indices = indices // dim
    return coord.flip(-1)


def image_histogram_equalization(image, number_bins=256):
    # from http://www.janeriksolem.net/2009/06/histogram-equalization-with-python-and.html

    # get image histogram
    image_histogram, bins = np.histogram(image.flatten(), number_bins, density=True)
    #image_histogram, bins = torch.histogram(image.flatten(), number_bins, density=True)
    #print(image_histogram.shape)
    cdf = image_histogram.cumsum() # cumulative distribution function
    #cdf = image_histogram.cumsum(dim=0) # cumulative distribution function
    
    
    cdf = 255 * cdf / cdf[-1] # normalize

    # use linear interpolation of cdf to find new pixel values
    image_equalized = np.interp(image.flatten(), bins[:-1], cdf)
    #image_equalized = torch.interp(image.flatten(), bins[:-1], cdf)

    return image_equalized.reshape(image.shape), cdf


         
def tt(tensor,dtype=None,device=None,requires_grad=False):
    if (type(tensor) in [int,float]):
        tensor = [tensor]
    
    if type(tensor) == torch.Tensor:
        dtype = dtype if dtype is not None else tensor.dtype
        device = device if device is not None else tensor.device
        
        if not requires_grad and tensor.requires_grad:
            return tensor.detach().to(device=device,dtype=dtype)
        return tensor.to(device=device,dtype=dtype)
    device = device if device is not None else "cpu"
    if dtype == None:
        return torch.tensor(tensor,requires_grad=requires_grad).to(device=device)
    return torch.tensor(tensor,requires_grad=requires_grad).to(device=device,dtype=dtype)

def different_shape(t1,t2):
    return (len(t1.shape)!=len(t2.shape)) or torch.any(tt(t1.shape)!=tt(t2.shape))

def different(t1,t2):
    if different_shape(t1,t2):
        return True
    if torch.any(t1!=t2):
        return True
    return False


def get_bb_numpy(img,dim,leading_axis=1):
    bb = []
    for d in range(dim):
        DIMS=np.arange(dim+leading_axis)
        DIMS = DIMS[DIMS!=d+leading_axis]
        indeces = np.where(np.abs(img).max(axis=tuple(DIMS))>0)[0]
        bb0 = indeces[0]
        bb1 = indeces[-1]
        bb += [[bb0,bb1]]
    return bb



 
def compute_scale_fact(patch_element_size,
                       shapes_mu,
                       depth,
                       pfield=32,
                       max_cover=0.5):
    
    virtual_shapes,_ = torch.min(shapes_mu/patch_element_size,dim=0)
    
    
    shape = max_cover*virtual_shapes/(32.0)
    fact = torch.pow(shape,torch.tensor(1.0/(depth-1.0)))
    scale_facts =  fact[:,None]**torch.arange(depth)
    

    return scale_facts

    


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def json_read(filename):
        if (os.path.isfile(filename)):
            with open(filename) as data_file:
                data = json.load(data_file)
            isfile=True;
        else:
            data={}
            isfile=False;
        return data, isfile       
    
def json_write(data,filename,sort_keys=True):
        with open(filename, 'w') as data_file:
            json.dump(data, data_file, indent=4, sort_keys=sort_keys, separators=(',', ':'))
    
class Timer(object):
    def __init__(self, name=None):
        self.name = name

    def __enter__(self):
        self.tstart = time.time()

    def __exit__(self, type, value, traceback):
        if self.name:
            print('[%s]' % self.name,)
        print('Elapsed: %s' % (time.time() - self.tstart))


    
def crop2shape(x,new_shape,offset=None,debug=False):   
    dim = len(x.shape) - 2      
    assert(dim>1)
    new_shape = np.array(new_shape[-dim:])
    old_shape = np.array(x.shape[-dim:])
    if offset is None:
        offset = (old_shape - new_shape) // 2 #+ np.array(offset[:dim])
    if debug:
        print("offset: {}".format(offset))
    if new_shape.size==2:
        return x[...,offset[0]:offset[0]+new_shape[0],offset[1]:offset[1]+new_shape[1]]
    return x[...,offset[0]:offset[0]+new_shape[0],offset[1]:offset[1]+new_shape[1],offset[2]:offset[2]+new_shape[2]]            
    

def rand_pic_array(pdf, maxvalue = 1):
    choice = random.uniform(0, maxvalue)
    left_pos = 0
    right_pos = pdf.size
    center = right_pos
    while (left_pos+1<right_pos):
        center = math.ceil((right_pos+left_pos)/2.0) 
        if (pdf[center-1]>=choice):
            right_pos=center
        else:
            left_pos=center
    return right_pos-1


def pdf_2_cumsum(pdf):
        pdf_64 = pdf.astype(dtype=np.float64)
        cumsum = np.cumsum(pdf_64.reshape(-1,))
        return (cumsum / cumsum[cumsum.size-1]).astype(dtype=np.float32)

def ind2sub(array_shape, ind):
    if len(array_shape) == 2:
        rows = (ind // array_shape[1])
        cols = (ind % array_shape[1])
        return (rows,cols)
    rows = ind // (array_shape[1]*array_shape[2])
    ind_ = ind - rows*(array_shape[1]*array_shape[2])
    cols = (ind_ // array_shape[2])
    level = (ind_ % array_shape[2])
    return (rows, cols, level)  


def ext(vec):
    shape = list(vec.shape)
    shape[-1] = 1
    return torch.cat([vec,torch.ones(shape,device=vec.device,dtype=vec.dtype)],dim=-1)

def quat2rot(aug_rotations_,device,dtype=torch.float32):
    aug_rotations = aug_rotations_.clone()
    num_batches = aug_rotations.shape[0]
    if aug_rotations.shape[1] == 4:
        rotate = tt(aug_rotations) 
        rotate[:,:3]= aug_rotations[:,:3]/torch.norm(aug_rotations[:,:3],dim=1, keepdim=True)
        qr = torch.cos(rotate[:,3]/2.0)
        sin_ = torch.sin(rotate[:,3]/2.0)
        qi = rotate[:,0] * sin_
        qj = rotate[:,1] * sin_
        qk = rotate[:,2] * sin_
        rot_mat = torch.zeros([num_batches,4,4],dtype = dtype,device=device)
        rot_mat[:,0,0] = 1.0-2.0*(qj**2+qk**2)
        rot_mat[:,0,1] = 2*(qi*qj+qk*qr)
        rot_mat[:,0,2] = 2*(qi*qk-qj*qr)
        
        rot_mat[:,1,0] = 2*(qi*qj-qk*qr)
        rot_mat[:,1,1] = 1-2*(qi**2+qk**2)
        rot_mat[:,1,2] = 2*(qj*qk+qi*qr)
        
        rot_mat[:,2,0] = 2*(qi*qk+qj*qr)
        rot_mat[:,2,1] = 2*(qj*qk-qi*qr)
        rot_mat[:,2,2] = 1-2*(qi**2+qj**2)
        rot_mat[:,3,3] = 1
    else:
        rotate = torch.squeeze(tt(aug_rotations))
        rot_mat = torch.zeros([num_batches,3,3],dtype = dtype,device=device)
        rot_mat[:,0,0] = torch.cos(rotate)
        rot_mat[:,0,1] = torch.sin(rotate)
        rot_mat[:,1,0] = -rot_mat[:,0,1] 
        rot_mat[:,1,1] = rot_mat[:,0,0]
        rot_mat[:,2,2] = 1

    return rot_mat            

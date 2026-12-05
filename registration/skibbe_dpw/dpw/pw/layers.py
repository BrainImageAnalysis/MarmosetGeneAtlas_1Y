import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import math
import random
import pickle
import copy
from . import tools as tls
from .settings import pw_settings 

def ND_op(dim,op):
    if hasattr(nn, op):
        return getattr(nn, op)
    if op[-1] == "_":
        op_ = op.replace("_",str(dim)+"d_")
    else:
        op_ = op+str(dim)+"d"
    assert(hasattr(nn, op_))
    return getattr(nn, op_)

class ND_OPS:
    MaxPool = lambda dim_, *args, **kwargs: nn.MaxPool2d(*args, **kwargs) if dim_ == 2 else nn.MaxPool3d(*args, **kwargs)
    AvgPool = lambda dim_, *args, **kwargs: nn.AvgPool2d(*args, **kwargs) if dim_ == 2 else nn.AvgPool3d(*args, **kwargs)
    Conv = lambda dim_, *args, **kwargs: nn.Conv2d(*args, **kwargs) if dim_ == 2 else nn.Conv3d(*args, **kwargs)
    ConvT = lambda dim_, *args, **kwargs: nn.ConvTranspose2d(*args, **kwargs) if dim_ == 2 else nn.ConvTranspose3d(*args, **kwargs)
    InstanceNorm = lambda dim_, *args, **kwargs: nn.InstanceNorm2d(*args, **kwargs) if dim_ == 2 else nn.InstanceNorm3d(*args, **kwargs)
    BatchNorm = lambda dim_, *args, **kwargs: nn.BatchNorm2d(*args, **kwargs) if dim_ == 2 else nn.BatchNorm3d(*args, **kwargs)
    Dropout = lambda dim_, *args, **kwargs: nn.Dropout2d(*args, **kwargs) if dim_ == 2 else nn.Dropout3d(*args, **kwargs)
    InstanceNorm_ = lambda dim_, *args, **kwargs: nn.InstanceNorm2d_(*args, **kwargs) if dim_ == 2 else nn.InstanceNorm3d_(*args, **kwargs)
    BatchNorm_ = lambda dim_, *args, **kwargs: nn.BatchNorm2d_(*args, **kwargs) if dim_ == 2 else nn.BatchNorm3d_(*args, **kwargs)
    Spectral_norm = lambda dim_, *args, **kwargs: torch.nn.utils.spectral_norm(*args, **kwargs) 
    Dropout_ = lambda dim_, *args, **kwargs: nn.Dropout2d_(*args, **kwargs) if dim_ == 2 else nn.Dropout3d_(*args, **kwargs)
    Sigmoid =  lambda dim_, *args, **kwargs: nn.Sigmoid()
    ReLU =  lambda dim_, *args, **kwargs: nn.ReLU()
    LeakyReLU =  lambda dim_, *args, **kwargs: nn.LeakyReLU(*args, **kwargs)
    Tanh =  lambda dim_, *args, **kwargs: nn.Tanh()
    Softmax =  lambda dim_, *args, **kwargs: nn.Softmax(*args, **kwargs)
    Identity = lambda dim_, *args, **kwargs: torch.nn.Identity(*args, **kwargs)
    FConv = lambda dim_, *args, **kwargs: torch.nn.functional.conv2d(*args, **kwargs) if dim_ == 2 else torch.nn.functional.conv3d(*args, **kwargs)

    @staticmethod
    def hasop(op):
        return hasattr(ND_OPS, op)
    
    @staticmethod
    def op(op):
        return getattr(ND_OPS, op)
    
    
    
def my_func_conv(t,kernel,groups,padding_mode=pw_settings.default_downscale_padding):

    #print(t.shape)
    #print(groups)
    #print(kernel.shape)
    
    kernel_size = tls.tt(kernel.shape[2:])
    padding = tuple((kernel_size//2).tolist())
    dim = len(kernel.shape[2:])
    
    #if pw_settings.default_downscale_padding in ["replicate",'reflect','circular']:
    if padding_mode in ["replicate",'reflect','circular']:
        conv_layer = ND_OPS.Conv(dim,
                                 in_channels=kernel.shape[0], 
                                 out_channels=kernel.shape[1],
                                 kernel_size=kernel_size.tolist(),
                                 bias=False,
                            padding=padding,
                            padding_mode=padding_mode,
                            groups=groups,device=t.device)
        conv_layer.weight.requires_grad = False
        
        #print(conv_layer.weight.shape)
       # print(kernel.shape)
#        conv_layer.weight[:] = kernel[:]
        conv_layer.weight[:,0,...] = kernel[:,0,...]
        with torch.no_grad():
            return  conv_layer(t)   
    else:
        return ND_OPS.FConv(dim,t, kernel, padding=padding,groups=groups)   



def lanczos_kernel_3(a=3):
    radius = a
    x = torch.linspace(-radius, radius, 2*radius+1)
    #kernel = torch.sin(math.pi*x)/(math.pi*x)
    kernel = a * torch.sinc(math.pi*x/a) * torch.sinc(math.pi*x/(a/2))
    kernel[radius] = 1.0
    kernel = kernel/kernel.sum()
    return kernel
    



def downscale_half(t,
                   method="gauss",
                   min_shape = 1,
                   gauss_width = 5,
                   sigma = None,
                   lanczos_window = 5,
                   lanczos_a = 2,
                   voxel_center_mode = None ):
        dim = len(t.shape) - 2

        shape = tls.tt(t.shape)

        shape_ = shape[2:]/2
      #  print(shape_)
        too_small = shape_<min_shape
        if torch.all(too_small):
            return t

        if voxel_center_mode is not None:
            too_small[voxel_center_mode] = True

        apply_kernel = True
        
        if method == "gauss":
            kernel_size = tls.tt((gauss_width,)*dim)
            #stride = tls.tt((2,)*dim)
            too_small = too_small.tolist()
            kernel_size[too_small] = 1
            #stride[too_small] = 1
            
            kernel = tls.gauss(w_size=kernel_size.tolist(),sigma=sigma,norm="sum")
            kernel = kernel.to(device=t.device)
            
            kernel = kernel[None,None,:]
            reps = [1 for a in range(len(kernel.shape))]
            reps[0] = t.shape[1]
            kernel = kernel.repeat(reps)
            
            #$print(kernel[0,0,0,...])
            
            #return ND_OPS.FConv(dim,t, kernel, padding=gauss_width//2,groups=t.shape[1],stride=stride.tolist())

        elif method == "lanczos":
            kernel_size = tls.tt((lanczos_window,)*dim)
            #stride = tls.tt((2,)*dim)
            too_small = too_small.tolist()
            kernel_size[too_small] = 1
            #stride[too_small] = 1
            
            kernel = tls.lanczos(w_size=kernel_size.tolist(),a=lanczos_a,norm="sum")
            kernel = kernel.to(device=t.device)
            
            kernel = kernel[None,None,:]
            reps = [1 for a in range(len(kernel.shape))]
            reps[0] = t.shape[1]
            kernel = kernel.repeat(reps)

        elif method == "one_hot_label":
            kernel_size = tls.tt((3,)*dim)
            #stride = tls.tt((2,)*dim)
            too_small = too_small.tolist()
            kernel_size[too_small] = 1
            #stride[too_small] = 1
            
            kernel = torch.ones(kernel_size.tolist())
            kernel = kernel.to(device=t.device)
            
            kernel = kernel[None,None,:]
            reps = [1 for a in range(len(kernel.shape))]
            reps[0] = t.shape[1]
            kernel = kernel.repeat(reps)

        elif method == "scale":
             apply_kernel = False
            
        else:
            raise NotImplementedError()

        if apply_kernel:
            padding = tuple((kernel_size//2).tolist())
            smoothed_img = ND_OPS.FConv(dim,t, kernel, padding=padding,groups=t.shape[1])
        else:
            smoothed_img = t
            
#        smoothed_img = ND_OPS.FConv(dim,t, kernel, padding=gauss_width//2,groups=t.shape[1])   
        result = torch.nn.functional.interpolate(smoothed_img, 
                                               size=shape_.round().to(dtype=torch.long).tolist(), 
                                               #mode="nearest")
                                               mode='bilinear' if dim == 2 else 'trilinear', 
                                               align_corners=True)
        if method == "one_hot_label":
            t = kernel.sum()/kernel.numel()
            result = (result>=t)*1.
        return result
                                               
def downscale_img(t,
                   element_size,
                   new_element_size,
                   method="gauss",
                   min_shape = 1,
                   gauss_width = 5,
                   sigma = None,
                   lanczos_window = 5,
                   lanczos_a = 2,
                   voxel_center_mode = None
                   ):
        dim = len(t.shape) - 2

        shape = tls.tt(t.shape)

        scale = (element_size / new_element_size).cpu()

        shape_ = torch.round(shape[2:] * scale)
      #  print(shape_)
        too_small = shape_<min_shape
        if torch.all(too_small):
            return t,element_size.copy()

        if voxel_center_mode is not None:
            too_small[voxel_center_mode] = True

            
        too_big = shape_>shape[2:]
        if torch.any(too_big):
            return t,element_size.clone()
        
        
        new_element_size = element_size *  (shape[2:]/shape_).to(device=element_size.device)
        
        
        if method == "gauss":
            kernel_size = tls.tt((gauss_width,)*dim)
            too_small = too_small.tolist()
            kernel_size[too_small] = 1
            
            kernel = tls.gauss(w_size=kernel_size.tolist(),sigma=sigma,norm="sum")
            kernel = kernel.to(device=t.device)
            
            kernel = kernel[None,None,:]
            reps = [1 for a in range(len(kernel.shape))]
            reps[0] = t.shape[1]
            reps[1] = t.shape[1]
            kernel = kernel.repeat(reps)
        
            smoothed_img = my_func_conv(t,
                                        kernel,
                                        t.shape[1],
                                        pw_settings.default_downscale_padding)
            
        elif method == "one_hot_label":
            kernel_size = tls.tt((3,)*dim)
            too_small = too_small.tolist()
            kernel_size[too_small] = 1
            
            kernel = torch.ones(kernel_size.tolist())
            kernel = kernel.to(device=t.device)
            
            kernel = kernel[None,None,:]
            reps = [1 for a in range(len(kernel.shape))]
            reps[0] = t.shape[1]
            kernel = kernel.repeat(reps)
            
            smoothed_img = my_func_conv(t,
                                        kernel,
                                        t.shape[1],
                                        pw_settings.default_downscale_padding)
            
        else:
            smoothed_img = t
            
            
        result = torch.nn.functional.interpolate(smoothed_img, 
                                               #size=shape_.round().to(dtype=torch.long).tolist(), 
                                               size=shape_.to(dtype=torch.long).tolist(),                                                
                                               #mode="nearest")
                                               mode='bilinear' if dim == 2 else 'trilinear', 
                                               align_corners=True),new_element_size  
        
        if method == "one_hot_label":
            t = kernel.sum()/kernel.numel()
            result = (result>=t)*1.
            
        return result

def downscale_half_(t,
                   method="AvgPool",
                   min_shape = 32,
                   gauss_width = 5,
                   sigma = None,
                   lanczos_window = 5,
                   lanczos_a = 2 ):
        dim = len(t.shape) - 2

        shape = tls.tt(t.shape)

        shape_ = shape[2:]/2
        too_small = shape_<min_shape
        if torch.all(too_small):
            return t
        
        
        if method == "gauss":
            kernel_size = tls.tt((gauss_width,)*dim)
            stride = tls.tt((2,)*dim)
            too_small = too_small.tolist()
            kernel_size[too_small] = 1
            stride[too_small] = 1
            
            kernel = tls.gauss(w_size=kernel_size.tolist(),sigma=sigma,norm="sum")
            kernel = kernel.to(device=t.device)
            
            kernel = kernel[None,None,:]
            reps = [1 for a in range(len(kernel.shape))]
            reps[0] = t.shape[1]
            kernel = kernel.repeat(reps)
            
            #$print(kernel[0,0,0,...])
            
            return ND_OPS.FConv(dim,t, kernel, padding=gauss_width//2,groups=t.shape[1],stride=stride.tolist())

        elif method == "lanczos":
            kernel_size = tls.tt((lanczos_window,)*dim)
            stride = tls.tt((2,)*dim)
            too_small = too_small.tolist()
            kernel_size[too_small] = 1
            stride[too_small] = 1
            
            kernel = tls.lanczos(w_size=kernel_size.tolist(),a=lanczos_a,norm="sum")
            kernel = kernel.to(device=t.device)
            
            kernel = kernel[None,None,:]
            reps = [1 for a in range(len(kernel.shape))]
            reps[0] = t.shape[1]
            kernel = kernel.repeat(reps)
            
            #$print(kernel[0,0,0,...])
            
            return ND_OPS.FConv(dim,t, kernel, padding=gauss_width//2,groups=t.shape[1],stride=stride.tolist())   
            #if dim == 2:
            #    return  t[:, :, ::2, ::2]
            #return  t[:, :, ::2, ::2, ::2]
        else:
        
            op = ND_op(dim,method)

            kernel_size = tls.tt((2,)*dim)
            stride = tls.tt((2,)*dim)
        

            too_small = too_small.tolist()
            #print(too_small)
            kernel_size[too_small] = 1
            stride[too_small] = 1
            pool = op(kernel_size=kernel_size.tolist(),
                     stride=stride.tolist())

            return pool(t)
  
  

    


class warp_layer(nn.Module):
        def __init__(self,dim,
                     ref_img = None,
                     src_img = None,
                     src_is_param = False,
                     debug = False):
            super().__init__()
            #self.ref_img = ref_img
            #self.ref_shape = ref_img.shape if type(ref_img)==torch.Tensor else ref_img
            self.set_ref_img(ref_img)
            self.src_img = src_img
            self.dim = dim
            self.scat = None
            self.debug = debug
            self.src_is_weight = src_is_param
            
            if self.src_is_weight:
                if type(self.src_img) == torch.Tensor:
                    self.src_img = torch.nn.Parameter(self.src_img)
                else:
                    raise NotImplementedError()
                    
            
            
        def scatter(self,inputs,in_im,scale=None,array_coords=False):
            if self.scat is None:
                self.scat = tls.scatterer()
            invers_coords_ = self.ctrafo(inputs,array_coords)
            
            if self.dim == 2:
                invers_coords_ = invers_coords_.permute(dims=[0,2,3,1])[...,[1,0]]
            else:
                invers_coords_ = invers_coords_.permute(dims=[0,2,3,4,1])[...,[2,1,0]]
            
            if self.debug:
                self.invers_coords_ = invers_coords_
            
            #out_shape =  self.ref_img.shape
            out_shape = self.ref_shape
            if scale is not None:
                out_shape = tls.tt(out_shape,dtype=torch.float)
                out_shape[2:]*=tls.tt(scale,dtype=torch.float)
                out_shape = out_shape.round()
                out_shape = list(out_shape.to(dtype=torch.long).numpy())

            patch = torch.zeros(out_shape)
                 
            self.scat.scatter_2_img(
                                invers_coords_,
                                in_im,
                                patch,
                                result_counts=None,
                                votes=None)
            
            return patch
            
        def ctrafo(self,inputs,array_coords=False):
            if array_coords:
                
                shape = tls.tt(self.ref_shape[2:])
                shape = shape.reshape((1,len(shape))+(1,)*len(shape))-1
                return (-1.0+(2.0/shape.to(device=inputs.device))*inputs)    
                
            return (-1.0+2.0*inputs)
                        
        def forward(self,inputs,array_coords = False):
            invers_coords_ = self.ctrafo(inputs,array_coords)
            if self.dim == 2:
                invers_coords_ = invers_coords_.permute(dims=[0,2,3,1])[...,[1,0]]
            else:
                invers_coords_ = invers_coords_.permute(dims=[0,2,3,4,1])[...,[2,1,0]]

            batch_size = invers_coords_.shape[0]
            shape = inputs.shape[2:]
            #modalities = self.ref_img.shape[1] 
            modalities = self.ref_shape[1] 
            
            patch = torch.zeros((batch_size,)+(modalities,)+tuple(shape),device=invers_coords_.device)
            
            in_shape = (1,)+(batch_size*invers_coords_.shape[1],) + tuple(invers_coords_.shape[2:-1])+(self.dim,)
            out_shape = (batch_size,)+ tuple(invers_coords_.shape[1:-1])
            
            if self.src_img.device != invers_coords_.device:
                self.src_img = self.src_img.to(invers_coords_.device)

                
            for l in range(modalities):
                patch[:,l,...] = torch.nn.functional.grid_sample(
                  self.src_img[:,l,None,...],
                  invers_coords_.reshape(in_shape),
                  align_corners=True).reshape(out_shape)
                return patch
          
        def set_ref_img(self,ref_img):
            
            self.ref_shape = ref_img.shape if type(ref_img)==torch.Tensor else ref_img
          #  print(self.ref_shape)
            
        def set_src_img(self,img):
            assert(not self.src_is_weight)
            self.src_img = img
            
            
            
            
            
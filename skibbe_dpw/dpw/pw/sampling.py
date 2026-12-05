#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar  1 18:02:54 2023

@author: skibbe
"""

from . import tools as tls
#from pw.layers import ND_OPS
from .layers import ND_OPS,my_func_conv
import torch 


def compute_sample_saliency_img(label_img,
                            max_pdf_resolution=64,
                            compute_abs=True):
    
    img_shape = tls.tt(label_img.shape)
    pdf_shape = torch.clamp(img_shape,max=max_pdf_resolution)
    
    dim = len(label_img.shape)-2
    device = label_img.device
    n_labels = label_img.shape[1]
    
    kernel_shape = torch.ceil(img_shape/pdf_shape).to(dtype=torch.int)
    kernel_shape[0] = n_labels
    kernel_shape[1] = 1
    kernel = torch.ones(kernel_shape.tolist(),device=device)
    
    label_img_ = torch.abs(label_img) if compute_abs else label_img
    if (torch.any(tls.tt(label_img.shape)>pdf_shape)):
        #pdf = ND_OPS.FConv(dim,label_img_, kernel,groups = n_labels)
       # print(kernel.shape)
        pdf = my_func_conv(label_img_, kernel,groups = n_labels)
        pdf = torch.nn.functional.interpolate(pdf,tuple(pdf_shape[2:]))
    else:
        return label_img_
    return pdf




def compute_sample_pdf(sample_from_patch,
                         patching_strategy,
                         sampling="training",
                         weights={"bg":1,"classes":1},
                        # saliency_epsilon = 0.01,
                         saliency_reduction = "max",
                         last_index_is_valid_mask = False,
                         compute_abs=True):
    dev = device=sample_from_patch.device
    
    class_weights = tls.tt(weights["classes"],device=dev)#
    
    dim = len(sample_from_patch.shape) - 2
    
    n_voxels = tls.tt(sample_from_patch.shape[2:]).prod()
    
    sum_dim = (2,3) if dim==2 else (2,3,4)
    

    valid_background = None
    if last_index_is_valid_mask:
        valid_background = sample_from_patch[:,-1,None,...] 
        class_labels = torch.abs(sample_from_patch[:,:-1,...]) if compute_abs else  sample_from_patch[:,:-1,...]
    else:
        class_labels = torch.abs(sample_from_patch) if compute_abs else sample_from_patch
    
    if patching_strategy in ["create_pdf"]:
        
        n_labels = class_labels.sum(dim=sum_dim)
        
        if sampling == "training":
            bg_weight = tls.tt(weights["bg"],device=dev)#
            
            
            class_weights = (class_weights[None,:] * (n_voxels+0.00001)/(n_labels+0.00001))
            
            class_weights = class_weights.view(tuple(class_weights.shape)+(1,)*dim)
            
            sample_buffer_bg = torch.logical_not(class_labels.amax(dim=1,keepdim=True) > 0)
            
            if valid_background is not None:
                sample_buffer_bg = torch.logical_and(
                    sample_buffer_bg,
                    valid_background >0.5)
          
            bg_weight = (bg_weight*n_voxels)/((sample_buffer_bg).sum(dim=sum_dim,keepdim=True)+0.00001)
            
            sample_buffer = (class_labels*class_weights).sum(dim=1,keepdim=True) + sample_buffer_bg*bg_weight
            
        elif sampling == "inference":
            
            class_weights = class_weights.view(tuple(class_weights.shape)+(1,)*dim)          
            
            if class_labels.shape[1] == 1:
                sample_buffer = class_labels.clone()
            elif saliency_reduction == "max":
                sample_buffer = (class_labels*class_weights).amax(dim=1)
            elif saliency_reduction == "sum":
                sample_buffer = (class_labels*class_weights).sum(dim=1)
            else:
                print("provide a valid saliency reduction method")
                assert(False)
            
        else:
            raise NotImplementedError()
            
        sample_buffer += 1.0/n_voxels
            
    if patching_strategy == "n_coarse2fine_valid":
        assert(valid_background is not None)
        sample_buffer =  valid_background  
        
    if patching_strategy == "n_coarse2fine_all":
        raise NotImplementedError()

    return sample_buffer




def compute_pdf_from_labels(label_img,
                            class_weights = None, 
                            max_pdf_resolution=64):
    
    img_shape = tls.tt(label_img.shape)
    pdf_shape = torch.clamp(img_shape,max=max_pdf_resolution)
    
    dim = len(label_img.shape)-2
    device = label_img.device
    n_labels = label_img.shape[1]
    
    kernel_shape = torch.ceil(img_shape/pdf_shape).to(dtype=torch.int)
    kernel_shape[0] = n_labels
    kernel_shape[1] = 1
    kernel = torch.ones(kernel_shape.tolist(),device=device)
    if (torch.any(tls.tt(label_img.shape)>pdf_shape)):
        #pdf = ND_OPS.FConv(dim,label_img, kernel,groups = n_labels)
        pdf = my_func_conv(label_img, kernel,groups = n_labels)
        pdf = torch.nn.functional.interpolate(pdf,tuple(pdf_shape[2:]))
    return pdf

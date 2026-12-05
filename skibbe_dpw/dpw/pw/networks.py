#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar  3 12:41:27 2023

@author: skibbe
"""

from .patchwork import pw_model
from . import tools as tls
from .layers import ND_OPS
import torch
from torch import nn
import math


       

class ConvBlock(nn.Module):
    def __init__(self,
                 dim,
                 in_channels,
                 out_channels,
                 conv_type='same',
                 kernel_size = 3,
                 padding = None,
                 stride = None,
                 linear_act = False,
                 padding_mode = "zeros",
                 batch_norm = True,
                 keep_res_dims = None,
                 patch_size = None,
                 ):
        super().__init__()
                     
        self.upscale = None
        self.norm = None
        self.conv = None

        if conv_type == "same":
            self.conv =  ND_OPS.Conv(dim,in_channels,
                                   out_channels,
                                   kernel_size = kernel_size,
                                   padding = 1 if padding is None else padding,
                                   stride = 1 if stride is None else stride,
                                   bias = not batch_norm,
                                   padding_mode = padding_mode)
        
        elif conv_type == "up":
            scale_factor = [2,]*dim
            if keep_res_dims is not None:
                for t_ in keep_res_dims:
                    scale_factor[t_] = 1
            
            self.upscale = torch.nn.Upsample(scale_factor=2, mode='nearest')
            if patch_size is not None:
                for d in range(dim):
                    scale_factor[d]*=patch_size[d]
                self.upscale = torch.nn.Upsample(size=tuple(scale_factor), mode='nearest')
            else:
                self.upscale = torch.nn.Upsample(scale_factor=tuple(scale_factor), mode='nearest')
            
            self.conv =  ND_OPS.Conv(dim,in_channels,
                                   out_channels,
                                   kernel_size = kernel_size,
                                   padding = 1 if padding is None else padding,
                                   stride =  1 if stride is None else stride,
                                   bias = not batch_norm,
                                   padding_mode = padding_mode)


        elif conv_type == "down":
             default_stride = [2,]*dim
             if keep_res_dims is not None:
                 for t_ in keep_res_dims:
                     default_stride[t_] = 1
                 
             self.conv =  ND_OPS.Conv(dim,in_channels,
                               out_channels,
                               kernel_size = kernel_size,
                               padding = 1 if padding is None else padding,
                               stride =  tuple(default_stride) if stride is None else stride,
                               bias = not batch_norm,
                               padding_mode = padding_mode)

        assert( self.conv is not None)
        if batch_norm:
            self.norm = ND_OPS.BatchNorm(dim,in_channels) 
        self.act = nn.Identity() if linear_act else nn.LeakyReLU()
                     
    
    def forward(self, x):
        
        if self.norm is not None:
            x = self.norm(x)
        
        x = self.act(x)
        
        
        if self.upscale is not None:
            x = self.upscale(x)
        x = self.conv(x)
        return x
    
    

class DoubleBlock(nn.Module):
    def __init__(self,
                 dim,
                 in_channels,
                 out_channels,
                 mid_channels = None,
                 kernel_size = 3,
                 padding = None,
                 stride = None,
                 linear_act = False,
                 padding_mode = "zeros",
                 batch_norm = True,
                 keep_res_dims = None,
                 ):
        super().__init__()    
        if mid_channels is None:
            mid_channels = out_channels

        self.layer_0 = ConvBlock(dim=dim,
                        in_channels=in_channels,
                        out_channels=mid_channels,
                        conv_type='same',
                        kernel_size = kernel_size,
                        padding = padding,
                        stride = stride,
                        linear_act = linear_act,
                        padding_mode = padding_mode,
                        batch_norm = batch_norm,
                        keep_res_dims = keep_res_dims,
                        )
        
        self.layer_1 = ConvBlock(dim=dim,
                        in_channels=mid_channels,
                        out_channels=out_channels,
                        conv_type='same',
                        kernel_size = kernel_size,
                        padding = padding,
                        stride = stride,
                        linear_act = linear_act,
                        padding_mode = padding_mode,
                        batch_norm = batch_norm,
                        keep_res_dims = keep_res_dims,
                        )
    def forward(self, x):
            
        x = self.layer_0(x)
        x = self.layer_1(x)
        
        return x
    

class RegTempNet(nn.Module):
    def __init__(self,
                 dim,
                 patch_size,
                 params = {}):
        super().__init__()

        self.net = Template_Unet(dim=dim,
                    query_size=patch_size,
                    in_channels = 1,
                    out_channels = dim,
                     **params,
                     )

    def forward(self,x_in,scale):
        return  self.net(x_in[:,:1,...],scale,x_in[:,1:,...])
    
class Unet(nn.Module):
    def __init__(self,
                 dim,
                 in_channels,
                 out_channels,
                 depth,
                 feat_fun = lambda d : 16*(d+1),
                 double_coder = False,
                 out_is_conv=False,
                 keep_res_dims = None,
                 input_channel_mask = None,
                 patch_size = None):

        super().__init__()
        
        if type(feat_fun) == list:
            tmp = [a for a in feat_fun]
            feat_fun = lambda d : tmp[d]
            

                     
        self.depth = depth
        self.dim = dim
        self.input_channel_mask = input_channel_mask

        self.model_dict = nn.ModuleDict()
        
        self.model_dict["preprocess"] = ND_OPS.Conv(dim,
                                      in_channels = in_channels,
                                      out_channels = feat_fun(0),
                                      kernel_size = 3,
                                      padding = 1,
                                      padding_mode = "replicate",
                                      bias = True) 

        
        
        if double_coder:
            enc_dec_fun = lambda dim, fin, fout : DoubleBlock(dim,
                                                              fin,
                                                      fout)
        else:
            enc_dec_fun = lambda dim, fin, fout : ConvBlock(dim,fin,
                                                      fout,
                                                        "same")
        
        for d in range(depth):
            self.model_dict["enc"+str(d)] = enc_dec_fun(dim,feat_fun(d),
                                                      feat_fun(d))

            
            #move this under "if d < depth-1:"
            self.model_dict["dec"+str(d)] = enc_dec_fun(dim,feat_fun(d),
                                                      feat_fun(d))
            
            if d < depth-1:
                
                self.model_dict["down"+str(d)] = ConvBlock(dim,feat_fun(d),
                                                            feat_fun(d+1),
                                                            "down",
                                                            keep_res_dims=keep_res_dims)

                patch_size_ = patch_size if patch_size is None else (tls.tt(patch_size)//((2)**(d+1))).tolist()
                self.model_dict["up"+str(d)] = ConvBlock(dim,feat_fun(d+1),
                                                            feat_fun(d)//2,
                                                            "up",
                                                            keep_res_dims=keep_res_dims,
                                                            patch_size=patch_size_)

                self.model_dict["skip"+str(d)] = ConvBlock(dim,feat_fun(d),
                                                            feat_fun(d)//2,
                                                            "same")

        if out_is_conv:
               self.model_dict["out"] = ND_OPS.Conv(dim,
                                              in_channels = feat_fun(0),
                                              out_channels = out_channels,
                                              kernel_size =1,
                                              padding = 0,
                                              padding_mode = "zeros",
                                              bias = True) 
        else:
            
            self.model_dict["out"] = ConvBlock(dim,feat_fun(0),
                                                out_channels = out_channels,
                                                conv_type="same",
                                                kernel_size=1,
                                                padding=0,
                                                linear_act=True) 

    def forward(self,x_in,scale):


        # to access the skip connection data
        tensors = {}

        if self.input_channel_mask is not None:
            x_in = self.model_dict["preprocess"](x_in[:,self.input_channel_mask,...])
        else:
            x_in = self.model_dict["preprocess"](x_in)

        # Unet Encoder    
        #
        # ecoder -> query_cat -> query_encoder -> [down,skip] 
        #
        for d in range(self.depth):
            
            # the inputs of the first encoder
            # is ether the pre-processed input
            # or the output from the last down operation
            enc_in = x_in if (d == 0) else down_out
            enc_out = self.model_dict["enc"+str(d)](enc_in)

            
            if d+1 < self.depth:
                down_out = self.model_dict["down"+str(d)](enc_out)

                tensors["skip"+str(d)] = self.model_dict["skip"+str(d)](enc_out)


        # Note: the bottleneck is the "last" enc for that 
        # we don't have a down and skip layer
        bottleneck_feats = enc_out

                
        # Unet Decoder    
        #            
        for d in range(self.depth-2,-1,-1):
            
            # we either upscale the bottleneck data
            # or the data from the previous decoder
            up_in = bottleneck_feats if (d == self.depth-2) else dec_out
                    
            up_out = self.model_dict["up"+str(d)](up_in)
            
            # catting skip connection data
            dec_in = torch.cat(
                        (
                         tensors["skip"+str(d)],
                         up_out
                        ),dim=1)

            dec_out = self.model_dict["dec"+str(d)](dec_in)
            #assert(d!=1)
            
            
            
        y = self.model_dict["out"](dec_out)
        return y    




class Query_Encoder(nn.Module):
    def __init__(self,
                 dim,
                 depth,
                 in_channels,
                 query_size, 
                 out_channels = None,
                 feat_fun = lambda d : 16*(d+1),
                 feat_fun_query = lambda d : 8*(d+1),
                 out_is_last = False,
                 keep_res_dims = None,
                 ):

        super().__init__()

        self.depth = depth
        self.out_channels = out_channels
        self.patch_size_t = query_size
        self.dim = dim
        
                     

        self.model_dict = nn.ModuleDict()

        self.model_dict["preprocess"] = ND_OPS.Conv(dim,
                                      in_channels = in_channels,
                                      out_channels = feat_fun(0),
                                      kernel_size = 3,
                                      padding = 1,
                                      padding_mode = "replicate",
                                      bias = True) 
                     
        
        for d in range(depth):
            # hier hatte ich kaese erzaehlt, hier sind es auch 16 * (d+1), nicht 8 * (d+1)
            self.model_dict["q_enc"+str(d)] = ConvBlock(dim,
                                                        feat_fun(d),
                                                        feat_fun(d),
                                                        "same",
                                                        keep_res_dims=keep_res_dims)
            
            if d < depth-1:
                self.model_dict["q_down"+str(d)] = ConvBlock(dim,
                                                             feat_fun(d),
                                                            feat_fun(d+1),
                                                            "down",
                                                            keep_res_dims=keep_res_dims)

        channel_in_key_encoder = feat_fun(depth-1)
        query_size_ = tls.tt(query_size)//2**(depth-1)
        if keep_res_dims is not None:
            query_size_[keep_res_dims] = tls.tt(query_size)[keep_res_dims]
        
        if self.out_channels is None:
            
            for d in range(depth):
                
                # -> nur der "query key" is (d+1)*8
                # -> ich nahm hier eigentlich einen ConvBlock, aber geht auch mit Conv2D
    
                self.model_dict["q_key"+str(d)] = ConvBlock(dim,
                                                            channel_in_key_encoder,
                                                            feat_fun_query(d),
                                                            "same",
                                                            kernel_size = query_size_.tolist(),
                                                            stride = query_size_.tolist(),
                                                            padding_mode = "zeros",
                                                            padding = 0,
                                                            keep_res_dims=keep_res_dims
                                                            ) 
        else:
            if out_is_last:
                self.model_dict["out"] = ND_OPS.Conv(dim,
                                              in_channels = channel_in_key_encoder,
                                              out_channels = self.out_channels,
                                              kernel_size = query_size_.tolist(),
                                              stride = query_size_.tolist(),
                                              padding = 0,
                                              padding_mode = "zeros",
                                              bias = True) 
                
            else:
                self.model_dict["out"] = ConvBlock(dim,
                                                            channel_in_key_encoder,
                                                            self.out_channels,
                                                            "same",
                                                            kernel_size = query_size_.tolist(),
                                                            stride = query_size_.tolist(),
                                                            padding_mode = "zeros",
                                                            padding = 0,
                                                            keep_res_dims=keep_res_dims
                                                            ) 
                
    
    def forward(self, x):

        query = self.model_dict["preprocess"](x)

        
        for d in range(self.depth):
            query = self.model_dict["q_enc"+str(d)](query)
            
            if d < self.depth-1:
                query = self.model_dict["q_down"+str(d)](query)
            
       
        if self.out_channels is None:
            query_keys = {}
            
            for d in range(self.depth):
                query_keys["q_key"+str(d)] = self.model_dict["q_key"+str(d)](query)
            
            return query_keys
        else:
            
            return self.model_dict["out"](query)
    
    

class Template_Unet(nn.Module):
    def __init__(self,
                 dim,
                 depth,
                 query_size,
                 in_channels,
                 out_channels,
                 feat_fun = lambda d : 16*(d+1),
                 feat_fun_query = lambda d : 8*(d+1)):

        super().__init__()

        self.depth = depth
        self.dim = dim

        self.model_dict = nn.ModuleDict()
        

        self.model_dict["query_encoder"] = Query_Encoder(dim,
                                                         depth = depth,
                                                         in_channels=in_channels,
                                                          query_size = query_size,
                                                        feat_fun=feat_fun,
                                                        feat_fun_query=feat_fun_query)


                     
        self.model_dict["preprocess"] = ND_OPS.Conv(dim,
                                      in_channels = in_channels,
                                      out_channels = feat_fun(0),
                                      kernel_size = 3,
                                      padding = 1,
                                      padding_mode = "replicate",
                                      bias = True) 

        
        for d in range(depth):
            self.model_dict["enc"+str(d)] = ConvBlock(dim,feat_fun(d),
                                                      feat_fun(d),
                                                        "same")

            
            # input from enc catted with q_key
            self.model_dict["enc_q_embed"+str(d)] = ConvBlock(dim,
                                                        #feat_fun(d)  +  feat_fun_query(d),
                                                        feat_fun(d),
                                                        feat_fun(d),
                                                        "same")

            
            self.model_dict["dec"+str(d)] = ConvBlock(dim,feat_fun(d),
                                                      feat_fun(d),
                                                        "same")
            
            if d < depth-1:
                self.model_dict["down"+str(d)] = ConvBlock(dim,feat_fun(d),
                                                            feat_fun(d+1),
                                                            "down")

                self.model_dict["up"+str(d)] = ConvBlock(dim,feat_fun(d+1),
                                                            feat_fun(d)//2,
                                                            "up")

                self.model_dict["skip"+str(d)] = ConvBlock(dim,feat_fun(d),
                                                            feat_fun(d)//2,
                                                            "same")

                
        self.model_dict["out"] = ConvBlock(dim,feat_fun(0),
                                            out_channels = out_channels,
                                            conv_type="same",
                                            kernel_size=1,
                                            padding=0,
                                            linear_act=True) 

    def forward(self,x_in,scale,query):

        query_keys = self.model_dict["query_encoder"](query)

        # to access the skip connection data
        tensors = {}

        x_in = self.model_dict["preprocess"](x_in)

        # Unet Encoder    
        #
        # ecoder -> query_cat -> query_encoder -> [down,skip] 
        #
        for d in range(self.depth):
            
            # the inputs of the first encoder
            # is ether the pre-processed input
            # or the output from the last down operation
            enc_in = x_in if (d == 0) else down_out
            enc_out = self.model_dict["enc"+str(d)](enc_in)

            # catting encoder output with query key:            
            if False:
                enc_q_in = torch.cat(
                            (
                             enc_out,
                             query_keys["q_key"+str(d)].repeat([1,1]+list(enc_out.shape[2:]))
                            ),dim=1)
            else:
                enc_q_in = enc_out + query_keys["q_key"+str(d)].repeat([1,1]+list(enc_out.shape[2:]))
                
            # mixing the catted tensor:
            enc_q_out = self.model_dict["enc_q_embed"+str(d)](enc_q_in)
            
            if d+1 < self.depth:
                down_out = self.model_dict["down"+str(d)](enc_q_out)

                tensors["skip"+str(d)] = self.model_dict["skip"+str(d)](enc_q_out)


        # Note: the bottleneck is the "last" enc_q_out for that 
        # we don't have a down and skip layer
        bottleneck_feats = enc_q_out

        
                
        # Unet Decoder    
        #
        # ecoder -> query_cat -> query_encoder -> [down,skip] 
        #            
        for d in range(self.depth-2,-1,-1):
            
            # we either upscale the bottleneck data
            # or the data from the previous decoder
            up_in = bottleneck_feats if (d == self.depth-2) else dec_out
                    
            up_out = self.model_dict["up"+str(d)](up_in)
            
            # catting skip connection data
            dec_in = torch.cat(
                        (
                         tensors["skip"+str(d)],
                         up_out
                        ),dim=1)

            dec_out = self.model_dict["dec"+str(d)](dec_in)
            
            
            
        y = self.model_dict["out"](dec_out)
        return y
    



class Affine_Net(nn.Module):
    def __init__(self,
                 in_channels,
                 patch_size_t,
                 feat_fun = lambda d : 32*(d+1),
                 dim = 2,
                 depth = 5,
                 grid_res = 1,
                 pyramid = True,
                 global_weight_norm = False,
                 out_is_last=False):
        super().__init__()
        
        
        if type(feat_fun) == list:
            tmp = [a for a in feat_fun]
            feat_fun = lambda d : tmp[d]
            
        self.dim = dim
        self.debug = [-1]
        self.debug_data = {}
        
        self.grid_res = grid_res
        self.pyramid = pyramid
        num_affine = 0
        
        
        self.support = {}
        
        if pyramid:
            for g in range(1,grid_res+1):
                num_affine += g**dim
                if g == 1:
                    self.A_w,self.support[g] = self.create_weights(g,patch_size_t,global_weight_norm )
                else:
                    tmp,self.support[g] = self.create_weights(g,patch_size_t,global_weight_norm )
                    self.A_w = torch.cat([self.A_w,tmp],dim=0)
            self.A_w /= self.A_w.sum(dim=0,keepdim=True)
        else:
                num_affine = grid_res**dim
                self.A_w,self.support[1] = self.create_weights(grid_res,patch_size_t,global_weight_norm)
      
            
        self.num_affine = num_affine
                
        self.encoder = Query_Encoder(
                 dim=dim,
                 depth = depth,
                 in_channels=in_channels,
                 query_size=patch_size_t,
                 out_channels=(dim*dim+dim)*num_affine,#grid_res**dim,
                 feat_fun = feat_fun,
                 out_is_last=out_is_last)
        
        
    def create_weights(self,
                       grid_res,
                       p_size,
                       global_weight_norm ):
        dev = "cpu"
        g = grid_res
        g_size = [g,g,g]
        support = tls.create_grid(g_size,device=dev,cat_tail=True)
        support = support * (g-1)/(g+1) + 1/(g+1)

        grid = tls.create_grid(p_size,device=dev,cat_tail=True)

        x1 = support.reshape([g**3,3])
        x2 = grid.reshape([p_size[0]*p_size[1]*p_size[2],3])
        dist = torch.cdist(x1,x2).reshape([g**3,p_size[0],p_size[1],p_size[2]])
        s = (1/g)**2
        w = torch.exp(-dist**2/s)
        if not global_weight_norm:
            w /= w.sum(dim=0,keepdim=True)
        return w, support       
        
    def forward(self,x_in,scale):        
        
        patch_size = self.encoder.patch_size_t
        
        dim = self.encoder.dim
        dev = x_in.device
        
        grid_res = self.grid_res
        num_affine = self.num_affine 
        affine_params = self.encoder(x_in)
        
        bs = affine_params.shape[0]
        unit_grid_c = tls.create_grid(patch_size,device=dev,cat_tail=False)
        
        if self.A_w.device != dev:
            self.A_w = self.A_w.to(device=dev)
        
        alpha_A = 0.25
        alpha_t = 0.1
  
        
        assert(dim==3)
        
        if grid_res > 1:
            tmp = affine_params.reshape([bs,num_affine,dim*dim+dim])
            A_t_field = (self.A_w[None,:,...,None]*tmp[:,:,None,None,None,...]).sum(dim=1)
        else:
            A_t_field = affine_params.reshape([bs,1,1,1,dim*dim+dim])
            
        shape_ = list(A_t_field.shape)

        A_field = torch.zeros(shape_[:-1]+[dim+1,dim+1],device=A_t_field.device)
        A_field[...,-1,-1] = 1
        A_field[...,:dim] = A_t_field.reshape(shape_[:-1]+[dim+1,dim])

        
        A = tls.my_mat_exp(alpha_A*A_field,10)
        A_ = A[...,:dim,:dim]
        t_ = A[...,-1,:dim].permute([0,4,1,2,3])
        
        tmp = torch.einsum('bjktuv,btuvkl->bltuvj',unit_grid_c[None,None,:,...]-0.5,A_)[...,0] +0.5 + alpha_t*t_
        delta = tmp -   unit_grid_c[None,...]
        
        if scale[0] in self.debug:
            
            self.debug_data[scale[0]] = {
                "t_":alpha_t+t_.clone(),
                "A_field":A.clone(),
                "min_":tmp.amin(dim=(0,2,3,4)),
                "max_":tmp.amax(dim=(0,2,3,4)),
                }
            
        return delta*patch_size.to(dev)[None,:,None,None,None]


class StackMorph_Affine_Net(nn.Module):
    def __init__(self,
                 in_channels,
                 patch_size_t,
                 feat_fun = lambda d : 32*(d+1),
                 depth = 5):
        super().__init__()

        print("new affine stackmorph net")
        dim = 3
        self.dim = dim
        self.debug = [-1]
        self.debug_data = {}
        
        self.support = {}
        self.num_affine = patch_size_t[0]
                
        self.encoder = Query_Encoder(
                 dim=dim,
                 depth = depth,
                 in_channels=in_channels,
                 query_size=patch_size_t,
                 out_channels=(2*2+2)*self.num_affine,
                 feat_fun = feat_fun,
                 out_is_last=False,
                 keep_res_dims=[0])
        
    def forward(self,x_in,scale):        
        
        patch_size = self.encoder.patch_size_t
        
        dim = self.encoder.dim
        dev = x_in.device
        
        num_affine = self.num_affine 
        affine_params = self.encoder(x_in)
        
        bs = affine_params.shape[0]
        unit_grid_c = tls.create_grid(patch_size[1:].tolist(),device=dev,cat_tail=False)
        
        alpha_A = 0.25
        alpha_t = 0.1
  
        
        assert(dim==3)
        
        A_t_field = affine_params.reshape([bs*num_affine,2*2+2])
            
        shape_ = list(A_t_field.shape)

        A_field = torch.zeros(shape_[:-1]+[3,3],device=A_t_field.device)
        A_field[...,-1,-1] = 1
        A_field[...,:2] = A_t_field.reshape(shape_[:-1]+[dim,dim-1])

        A = tls.my_mat_exp(alpha_A*A_field,10)[0,0,0,...]
        A_ = A[...,:2,:2]
        t_ = A[...,-1,:2]#.permute([0,4,1,2,3])
        
        
        tmp = tls.mm_A_c2c(unit_grid_c[None,...]-0.5,A_) + 0.5 + alpha_t * t_[...,None,None]
        delta = (tmp -   unit_grid_c[None,...]).reshape([bs,patch_size[0],2,patch_size[1],patch_size[2]])
        delta = delta.permute([0,2,1,3,4])
        delta = torch.cat([delta,torch.zeros([bs,1]+patch_size.tolist(),device=delta.device)],dim=1)
        
        return delta*patch_size.to(dev)[None,:,None,None,None]

class StackMorph_Affine_Net_old(nn.Module):
    def __init__(self,
                 in_channels,
                 patch_size_t,
                 feat_fun = lambda d : 32*(d+1),
                 depth = 5):
        super().__init__()

        dim = 3
        self.dim = dim
        self.debug = [-1]
        self.debug_data = {}
        
        self.support = {}
        self.num_affine = patch_size_t[0]
                
        self.encoder = Query_Encoder(
                 dim=dim,
                 depth = depth,
                 in_channels=in_channels,
                 query_size=patch_size_t,
                 out_channels=(dim*dim+dim)*self.num_affine,
                 feat_fun = feat_fun,
                 out_is_last=False,
                 keep_res_dims=[0])
        
    def forward(self,x_in,scale):        
        
        patch_size = self.encoder.patch_size_t
        
        dim = self.encoder.dim
        dev = x_in.device
        
        num_affine = self.num_affine 
        affine_params = self.encoder(x_in)
        
        bs = affine_params.shape[0]
        unit_grid_c = tls.create_grid([1]+patch_size[1:].tolist(),device=dev,cat_tail=False)
        
        alpha_A = 0.25
        alpha_t = 0.1
  
        
        assert(dim==3)
        
        A_t_field = affine_params.reshape([bs*num_affine,dim*dim+dim])
            
        shape_ = list(A_t_field.shape)

        A_field = torch.zeros(shape_[:-1]+[dim+1,dim+1],device=A_t_field.device)
        A_field[...,-1,-1] = 1
        A_field[...,:dim] = A_t_field.reshape(shape_[:-1]+[dim+1,dim])

        A = tls.my_mat_exp(alpha_A*A_field,10)[0,0,...]
        A_ = A[...,:dim,:dim]
        t_ = A[...,-1,:dim]#.permute([0,4,1,2,3])
        
        
        tmp = tls.mm_A_c2c(unit_grid_c[None,...]-0.5,A_) + 0.5 + alpha_t * t_[...,None,None,None]
        delta = (tmp -   unit_grid_c[None,...]).reshape([bs,patch_size[0],3,patch_size[1],patch_size[2]])
        delta = delta.permute([0,2,1,3,4])
        
        return delta*patch_size.to(dev)[None,:,None,None,None]
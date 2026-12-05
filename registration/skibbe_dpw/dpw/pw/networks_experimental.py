#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Sep 22 21:19:17 2023

@author: skibbe
"""

from .patchwork import pw_model
from . import tools as tls
from .layers import ND_OPS
import torch
from torch import nn
import math
from .networks_old import ConvBlock

class split_ND_UNET_encoder(nn.Module):
    def __init__(self,
                 in_channels,
                 feat_fun = lambda d : 16*(d+1),
                 feat_fun_q = lambda d : 8*(d+1),
                 query_size = None,
                 upscale = "upscale_conv",#"upscale_conv", # or "up"
                 downscale = "down_k3", # or "down_k2"
                 dim = 2,
                 depth = 5,
                 cat_q = True,
                 preprocess = True):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.model_dict = nn.ModuleDict()
        self.cat_q = cat_q
        self.query = feat_fun_q is not None
        self.preprocess = preprocess
                     
        if feat_fun_q is None:
            feat_fun_q = feat_fun
            
        block = lambda cin,cout,btype,**kwargs : ConvBlock(dim,
                              in_channels=cin,
                              out_channels=cout,
                              btype=btype,**kwargs)

        if self.preprocess:
            self.model_dict["IN"] = ND_OPS.Conv(dim,
                                  in_channels=in_channels,
                                  out_channels=feat_fun(0),
                                  kernel_size = 3,
                                  padding = 1,
                                  padding_mode = "replicate",
                                  bias = True)

        for d in range(depth):
            cin = feat_fun(d)
            
            if d == 0 and not self.preprocess:
                cin = in_channels
                
            cout = feat_fun(d)
            self.model_dict["enc"+str(d)] = block(cin,cout,"same")

            if not self.query:
                query_size_ = query_size//2**(depth-1)

                self.model_dict["q_key"+str(d)] = block(
                                                      cin=feat_fun(depth-1),
                                                      cout=feat_fun_q(d),
                                                      btype="same",
                                                      kernel_size = query_size_.tolist(),
                                                      padding = 0,
                                                      stride = query_size_.tolist(),
                                                      padding_mode = "replicate",
                                                      bias = True)

            if  self.query:
                if self.cat_q:
                    cin = feat_fun(d) + feat_fun_q(d)
                else:
                    cin = feat_fun(d) 
                cout = feat_fun(d)
                self.model_dict["enc_q_embed"+str(d)] = block(cin,cout,"same",name="enc_q_embed"+str(d))
            
        for d in range(depth-1):
            cin = feat_fun(d)
            cout = feat_fun(d+1)
            self.model_dict["down"+str(d)] = block(cin,cout,downscale)

        

            
    def forward(self,x_in,query_tensors=None):

        tensors = {}
      #  query_maps = []

        if self.preprocess:
            x_in = self.model_dict["IN"](x_in)
        for d in range(self.depth):
            key = "enc"+str(d)
            x_in = x_in if d == 0 else tensors["down"+str(d-1)]
            tensors[key] = self.model_dict[key](x_in)
            
            if self.query:
                x_in_k = tensors["enc"+str(d)]
                x_in_q = query_tensors["q_key"+str(d)].repeat([1,1]+list(tensors["enc"+str(d)].shape[2:]))
                
                if self.cat_q :
                    x_in = torch.cat(
                            (
                             tensors["enc"+str(d)],
                             query_tensors["q_key"+str(d)].repeat([1,1]+list(tensors["enc"+str(d)].shape[2:]))
                            ),dim=1)
                    
                    n_q_feats = query_tensors["q_key"+str(d)].shape[1]
                  #  query_maps += [x_in[:,-2*n_q_feats:,...]]
                    key = "enc_q_embed"+str(d)
                    tensors[key] = self.model_dict[key](x_in)
                else:
                    n_q = x_in_q.shape[1]
                   # query_maps += [x_in_k[:,:n_q,...]*1,x_in_q]
                    x_in_k[:,:n_q,...] += x_in_q
                    key = "enc_q_embed"+str(d)
                    tensors[key] = self.model_dict[key](x_in_k)
                
            if d+1 < self.depth:
                key = "down"+str(d)
                if self.query:
                    x_in = tensors["enc_q_embed"+str(d)]
                else:
                    x_in = tensors["enc"+str(d)]
                tensors[key] = self.model_dict[key](x_in)

        if not self.query:                
            xin = tensors["enc"+str(self.depth-1)]
            for d in range(self.depth):
                key = "q_key"+str(d)
                tensors[key] = self.model_dict[key](xin)

        return tensors




class split_ND_UNET(nn.Module):
#    A simple (ND) Unet
#    :param feat_fun: function that maps depth to features
#    :param emb_type: either "add" or "norm"

    
    def __init__(self,
                 in_channels = 2,
                 out_channels = 2,
                 query_size = tls.tt([32,32,32]),
                 feat_fun = lambda d : 16*(d+1),
                 feat_fun_q = lambda d : 8*(d+1),
                 upscale = "upscale_conv",#"upscale_conv", # or "up"
                 downscale = "down_k3", # or "down_k2"
                 dim = 2,
                 depth = 5,
                 cat_q=True):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.model_dict = nn.ModuleDict()
        

        self.query_encoder = split_ND_UNET_encoder(
                     in_channels=feat_fun(0),
                     feat_fun = feat_fun_q,
                     feat_fun_q = None,# lambda d : 8*(d+1),
                     query_size = tls.tt([32,32,32]),
                     upscale = "upscale_conv",#"upscale_conv", # or "up"
                     downscale = "down_k3", # or "down_k2"
                     dim = 3,
                     depth = 5,
                     preprocess = False)

        self.unet_encoder = split_ND_UNET_encoder(
                     in_channels=feat_fun(0),
                     feat_fun = feat_fun,
                     feat_fun_q = feat_fun_q,
                     upscale = "upscale_conv",#"upscale_conv", # or "up"
                     downscale = "down_k3", # or "down_k2"
                     dim = 3,
                     depth = 5,
                     preprocess = False)

                     

        block = lambda cin,cout,btype,**kwargs : ConvBlock(dim,
                                              in_channels=cin,
                                              out_channels=cout,
                                              btype=btype,**kwargs)
        
        self.model_dict["IN"] = ND_OPS.Conv(dim,
                                              in_channels=in_channels//2,
                                              out_channels=feat_fun(0),
                                              kernel_size = 3,
                                              padding = 1,
                                              padding_mode = "replicate",
                                              bias = True)
        

        

            
        for d in range(depth-1):
            
            cin = feat_fun(d+1)
            cout = feat_fun(d)//2
            self.model_dict["up"+str(d)] = block(cin,cout,upscale)
            
        for d in range(depth):
            cin = feat_fun(d)
            cout = feat_fun(d)
            self.model_dict["dec"+str(d)] = block(cin,cout,"same")
            
        for d in range(depth-1):
            cin = feat_fun(d)
            cout = feat_fun(d)//2
            if True:
                self.model_dict["skip"+str(d)] = block(cin,cout,"same")

        cin = feat_fun(0)    
        cout = out_channels
        self.model_dict["out"] = block(cin,cout,"same",kernel_size=1,padding=0,act="Identity",norm=None)
        
            
    def forward(self,x_in,scale=None):

        x_in_c = x_in.shape[1]//2
        x_in_0 = self.model_dict["IN"](x_in[:,x_in_c:,...])
        x_in_1 = self.model_dict["IN"](x_in[:,:x_in_c,...])

        
        query_0 = self.query_encoder(x_in_0)
        query_1 = self.query_encoder(x_in_1)

        
        enc_0 = self.unet_encoder(x_in_0,query_1)
        enc_1 = self.unet_encoder(x_in_1,query_0)

        
        tensors = {}
        if True:
            for d in range(self.depth-1):
                key = "skip"+str(d)
                x_in = enc_0["enc_q_embed"+str(d)] + enc_1["enc_q_embed"+str(d)]
                tensors[key] = self.model_dict[key](x_in)
           
        for d in range(self.depth-2,-1,-1):
            key = "up"+str(d)
            if d == self.depth-2:
                x_in = enc_0["enc_q_embed"+str(d+1)] + enc_1["enc_q_embed"+str(d+1)]
            else:
                x_in = tensors["dec"+str(d+1)]
                    
            tensors[key] = self.model_dict[key](x_in)
            key = "dec"+str(d)
            if True:
                x_in = torch.cat(
                        (
                         tensors["skip"+str(d)],
                         tensors["up"+str(d)]
                        ),dim=1)
            else:
                x_in = tensors["up"+str(d)]
            tensors[key] = self.model_dict[key](x_in)
            
        y = self.model_dict["out"](tensors["dec0"])
        return y
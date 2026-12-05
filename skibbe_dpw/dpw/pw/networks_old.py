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

class ConvBlock(nn.Module):
#    A simple convolution block (ND) which can easily be extended to a full ResNet block
#    embedding -> norm -> activation -> convolution
#    :param emb_channels: number of emb_channels. Set it to 0 to turn of embedding
#    :param emb_type: either "add" or "norm"
#    :param btype: either "same" or "up"(transpose conv)/"upscale_conv"(NN upscale + conv) or "down","down_k3"(kernel size is 3)

    def __init__(self,
                 dim,
                 in_channels,
                 out_channels,
                 emb_channels=0,
                 norm = 'BatchNorm',
                 btype='same',
                 act = 'LeakyReLU',
                 emb_type = "add", 
                 name = None,
                 **kwargs
                 ):
        super().__init__()
        self.dim = dim
        self.btype = btype 
        self.emb_type = emb_type 
        assert(btype in ["same","upscale_conv","down_k2","up","down_k3","full"])

        #if btype not in ["full"]:
        conv_args = {}
        conv_args["kernel_size"] = 3 if btype in ["same","upscale_conv","down_k3"] else 2
        conv_args["stride"] = 1 if btype in ["same","upscale_conv"] else 2
        conv_args["padding"] = 1 if btype in ["same","upscale_conv","down_k3"] else 0
        conv_args["padding_mode"] = "zeros"#'replicate' if btype in ["same","upscale_conv","down_k3"] else "zeros"
        conv_args["bias"] = norm is None,
        conv = ND_OPS.ConvT if  btype=='up' else ND_OPS.Conv 

        conv_args.update(kwargs)
        
        if name is not None:
            self.name = name
        
        self.conv = conv(self.dim,
                          in_channels,
                          out_channels,
                          **conv_args)
      #  else:
       #     self.conv = nn.Linear(in_channels, out_channels,bias = norm is None)
        
        self.upscale = None
        if btype in ["upscale_conv"]:
            self.upscale = torch.nn.Upsample(scale_factor=2, mode='nearest')

        self.norm = None if norm is None else getattr(ND_OPS,norm)(self.dim,in_channels) 
        self.act = getattr(ND_OPS,act)(self.dim) 
        
        if emb_channels>0:
            self.emb = nn.Sequential(
                nn.LeakyReLU(),
                nn.Linear(emb_channels,
                          in_channels if emb_type == "add" else 2*in_channels)
            )

    
    def forward(self, x,time_emb=None):
        
        if time_emb is not None:
            #emb = tls.unsqueeze_(self.emb(time_emb),self.dim)
            if self.dim == 2:
                emb = self.emb(time_emb)[...,None,None]
            else:
                emb = self.emb(time_emb)[...,None,None,None]
            if self.emb_type == "add":
                x = x + emb
            else:
                (offset,scale) = torch.tensor_split(emb,2,dim=1)
                x = (x+offset)*scale
            
            
        if self.norm is not None:
            x = self.norm(x)
            
        x = self.act(x)
        
        if self.upscale is not None:
            x = self.upscale(x)
            
        x = self.conv(x)
        return x
    
    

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
    
    
    
        
class simple_ND_UNET(nn.Module):
#    A simple (ND) Unet
#    :param feat_fun: function that maps depth to features
#    :param emb_type: either "add" or "norm"
    def __init__(self,
                 in_channels,
                 out_channels,
                 feat_fun = lambda d : 32*(d+1),
                 time_embedding = False,
                 emb_channels = 128,
                 embedding_dim = 64,
                 emb_type = "add",
                 upscale = "upscale_conv",#"upscale_conv", # or "up"
                 downscale = "down_k3", # or "down_k2"
                 dim = 2,
                 depth = 5):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.model_dict = nn.ModuleDict()
        self.time_embedding = time_embedding 
        #print("$$$$$$$$$$$$$$$$$2")
      #  print(time_embedding)
        
        
        self.emb_channels = 0
        if time_embedding:
            self.emb_channels = emb_channels
            self.embedding_dim = embedding_dim
            self.model_dict["time_emb"] = nn.Sequential(
                nn.Linear(self.embedding_dim,self.emb_channels),
                nn.LeakyReLU(),
                nn.Linear(self.emb_channels,self.emb_channels)
            )
        
        block = lambda cin,cout,btype,**kwargs : ConvBlock(dim,
                                              in_channels=cin,
                                              out_channels=cout,
                                              emb_channels = self.emb_channels,
                                              emb_type = emb_type,
                                              btype=btype,**kwargs)
        
        self.model_dict["IN"] = ND_OPS.Conv(dim,
                                              in_channels=in_channels,
                                              out_channels=feat_fun(0),
                                              kernel_size = 3,
                                              padding = 1,
                                              padding_mode = "replicate",
                                              bias = True)
        for d in range(depth):
            cin = feat_fun(d)
            cout = feat_fun(d)
            self.model_dict["enc"+str(d)] = block(cin,cout,"same")
            
        for d in range(depth-1):
            cin = feat_fun(d)
            cout = feat_fun(d+1)
            self.model_dict["down"+str(d)] = block(cin,cout,downscale)
            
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
                self.model_dict["skip"+str(d)] = block(cin,cout,"same")#,emb_channels = self.emb_channels)

        cin = feat_fun(0)    
        cout = out_channels
        self.model_dict["out"] = block(cin,cout,"same",kernel_size=1,padding=0,act="Identity",norm=None)
        
            
        
    #def forward(self,x_in,scale,timesteps=None):
    def forward(self,x_in,scale):
        time_emb = None
        if self.time_embedding:
            #print(scale)
            
            timesteps = torch.ones([x_in.shape[0]],device=x_in.device)*scale[0]
        #if timesteps is not None:
            time_emb = time_embedding(timesteps,
                                          embedding_dim=self.embedding_dim,
                                          max_period=10000)
            time_emb = self.model_dict["time_emb"](time_emb)
            
        
        tensors = {}
        x_in = self.model_dict["IN"](x_in)
        for d in range(self.depth):
            key = "enc"+str(d)
            x_in = x_in if d == 0 else tensors["down"+str(d-1)]
            tensors[key] = self.model_dict[key](x_in,time_emb)

            if d+1 < self.depth:
                key = "down"+str(d)
                x_in = tensors["enc"+str(d)]
                tensors[key] = self.model_dict[key](x_in,time_emb)
                
        if True:
            for d in range(self.depth-1):
                key = "skip"+str(d)
                x_in = tensors["enc"+str(d)]
                tensors[key] = self.model_dict[key](x_in,time_emb)
            
        for d in range(self.depth-2,-1,-1):
            key = "up"+str(d)
            if d == self.depth-2:
                x_in = tensors["enc"+str(d+1)]
            else:
                x_in = tensors["dec"+str(d+1)]
                    
            tensors[key] = self.model_dict[key](x_in,time_emb)
            key = "dec"+str(d)
            if True:
                x_in = torch.cat(
                        (
                         tensors["skip"+str(d)],
                         tensors["up"+str(d)]
                        ),dim=1)
            else:
                x_in = tensors["up"+str(d)]
            tensors[key] = self.model_dict[key](x_in,time_emb)
            
        y = self.model_dict["out"](tensors["dec0"])
        return y


    

class simple_ND_Encoder(nn.Module):
#    A simple (ND) Unet
#    :param feat_fun: function that maps depth to features
#    :param emb_type: either "add" or "norm"
    def __init__(self,
                 in_channels,
                 out_channels,
                 patch_size_t,
                 feat_fun = lambda d : 32*(d+1),
                 time_embedding = False,
                 emb_channels = 128,
                 embedding_dim = 64,
                 emb_type = "add",
                 downscale = "down_k3", # or "down_k2"
             #    output_act = 'LeakyReLU',
             #   output_norm = 'BatchNorm',
                 dim = 2,
                 depth = 5):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.model_dict = nn.ModuleDict()
        self.patch_size_t = patch_size_t.clone()
        
        
        self.emb_channels = 0
        if time_embedding:
            self.emb_channels = emb_channels
            self.embedding_dim = embedding_dim
            self.model_dict["time_emb"] = nn.Sequential(
                nn.Linear(self.embedding_dim,self.emb_channels),
                nn.LeakyReLU(),
                nn.Linear(self.emb_channels,self.emb_channels)
            )
        
        block = lambda cin,cout,btype,**kwargs : ConvBlock(dim,
                                              in_channels=cin,
                                              out_channels=cout,
                                              emb_channels = self.emb_channels,
                                              emb_type = emb_type,
                                              btype=btype,
                                              #name=name,
                                              **kwargs)
        
        self.model_dict["IN"] = ND_OPS.Conv(dim,
                                              in_channels=in_channels,
                                              out_channels=feat_fun(0),
                                              kernel_size = 3,
                                              padding = 1,
                                              padding_mode = "replicate",
                                              bias = True)
        
        
        out_k_size = self.patch_size_t.clone()
        for d in range(depth):
            cin = feat_fun(d)
            cout = feat_fun(d)
            self.model_dict["enc"+str(d)] = block(cin,cout,"same")
            
        #for d in range(depth):
            cin = feat_fun(d)
            cout = feat_fun(d+1)
            self.model_dict["down"+str(d)] = block(cin,cout,downscale)
            
            #if d<depth-1:
            out_k_size //= 2

        
        cin = feat_fun(depth)    
        cout = out_channels
        
        #print(out_k_size)
        #self.model_dict["out_pre"] = block(cin,cin,"same",kernel_size=out_k_size,stride=out_k_size)
        #self.model_dict["out"] = block(cin,cout,"same",kernel_size=1,padding=0,norm=None,bias=False)
                     
#        self.model_dict["out"] = block(cin,cout,"same",padding=0,kernel_size=out_k_size,stride=out_k_size,act=output_act,norm=output_norm)
        self.model_dict["out"] = block(cin,cout,"same",padding=0,kernel_size=out_k_size,stride=out_k_size)
        
        
      #  print("yea")
        print("out_k_size: {}".format(out_k_size))
        
        
        
    def forward(self,x_in,timesteps=None):
        time_emb = None
        if timesteps is not None:
            time_emb = time_embedding(timesteps,
                                          embedding_dim=self.embedding_dim,
                                          max_period=10000)
            time_emb = self.model_dict["time_emb"](time_emb)
            
        
        tensors = {}
        x_in = self.model_dict["IN"](x_in)
        for d in range(self.depth):
            key = "enc"+str(d)
            x_in = x_in if d == 0 else tensors["down"+str(d-1)]
            tensors[key] = self.model_dict[key](x_in,time_emb)

            #if d+1 < self.depth:
            key = "down"+str(d)
            x_in = tensors["enc"+str(d)]
            tensors[key] = self.model_dict[key](x_in,time_emb)
                
        
            
        
        #pre = self.model_dict["out_pre"](tensors["down"+str(self.depth-1)])
        #y = self.model_dict["out"](pre)
        
       # print(tensors["down"+str(self.depth-1)].shape)
        y = self.model_dict["out"](tensors["down"+str(self.depth-1)])
        
        
        #y += torch.eye(self.dim)
        #print(y.shape)#
        #y = self.model_dict["out"](tensors["down"+str(self.depth-1)])
        
        return y    
    
    

class ifft_layer(nn.Module):
    def __init__(self,
                 in_channels,
                 patch_size_t,
                 dim,
                 K):
        super().__init__()
        self.K = K
        self.patch_size_t = patch_size_t
        self.dim = dim
        
        indx = []
        self.pf = 2
        patch_size_t_ = self.patch_size_t*self.pf
        
        patch_size_t_[-1] = patch_size_t_[-1] // 2 + 1
        self.patch_size_t_ = patch_size_t_
        n_coeffs = 0

        for k1 in range(min(patch_size_t_[0],K+1)):
            for k2 in range(min(patch_size_t_[1],K+1)):
                if dim == 2:
                    if k1+k2 <= K:
                        #print(k1," ",k2)
                        indx += [k1*patch_size_t_[1]+k2]
                        n_coeffs += 1
                else:
                    for k3 in range(min(patch_size_t_[2],K+1)):
                        if k1+k2+k3 <= K:
                            #print(k1," ",k2," ",k3)
                            indx += [(k1*patch_size_t_[1]+k2)*patch_size_t_[2]+k3]
                            n_coeffs += 1
            
      
        self.indx = torch.tensor(indx)
        self.indx_ = self.indx.clone()
        
        n_coeff_t = ifft_layer.get_input_length(K,dim,patch_size_t,self.pf)
        
      #  print(n_coeff_t)
     #   print(n_coeffs)
        
        assert(n_coeff_t == n_coeffs)
        self.n_coeffs = n_coeffs
        
   
    
    @staticmethod
    def get_input_length(K,dim,patch_size_t,pf=2):
        #return (((K)+1)*((K)+2))//2
        dim = patch_size_t.shape[0]
        n_coeffs = 0
        pfield_ = (patch_size_t*pf)
       # print(pfield_)
        
        #pfield_ = list(np.array(self.pfield))
        pfield_[-1] = pfield_[-1] // 2 + 1
       # print(pfield_)
        print("K is ",K)
        for k1 in range(min(pfield_[0],K+1)):
            for k2 in range(min(pfield_[1],K+1)):
                if dim == 3:
                    for k3 in range(min(pfield_[2],K+1)):
                        if k1+k2+k3 <= K:
                            #print(k1," ",k2," ",k3)
                            n_coeffs += 1
                else:
                    if k1+k2 <= K:
                       # print(k1," ",k2)
                        n_coeffs += 1
        return n_coeffs
    
    def forward(self, x_in):
        
            shape = list(x_in.shape)
            dev = x_in.device
            
            shape[1] = tls.tt(shape[1:]).prod()//(2*self.n_coeffs)
            shape[2] = 2*self.n_coeffs
            #shape = [shape[0],shape[1],shape[2:].prod()]
            shape = [shape[0],shape[1],shape[2]]
           # print(shape)
            input_ = x_in.reshape(shape)
            Ti = torch.zeros([shape[0],shape[1]]+self.patch_size_t_.cpu().tolist(),dtype=torch.complex64,device=dev)
            
            input_ /= math.sqrt(self.n_coeffs)
            coeff_r = input_[:,:,:self.n_coeffs]
            coeff_i = input_[:,:,self.n_coeffs:]
            coeff = torch.complex(coeff_r,coeff_i) 
            
            offset_c = self.patch_size_t_.prod().cpu().item()
            offset_b = offset_c*shape[1]
            
            if (len(self.indx_.shape)!=len(coeff.shape)) or \
                (torch.tensor(self.indx_.shape) != torch.tensor(coeff.shape)).any() or \
                    self.indx_.device!=dev:
                print("updaing scatter indx")
                self.indx_ = torch.zeros(coeff.shape,dtype=torch.int64,device=dev)
                for b in range(shape[0]):
                    for c in range(shape[1]):
                        self.indx_[b,c,...] = self.indx+c*offset_c+b*offset_b
            
            fft_n = "forward"
            
            Ti.view(-1).scatter_(0,self.indx_.view(-1),coeff.view(-1))
            
            if self.dim == 2:
                y = torch.fft.irfft2(Ti,norm=fft_n)[:,:,:self.patch_size_t[0],:self.patch_size_t[1]]
                return y
            return torch.fft.irfftn(Ti,norm=fft_n,dim=(2,3,4))[:,:,:self.patch_size_t[0],:self.patch_size_t[1],:self.patch_size_t[2]]
    



class Fourier_Net(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 patch_size_t,
                 feat_fun = lambda d : 32*(d+1),
                 downscale = "down_k3", # or "down_k2"
                 dim = 2,
                 K = 6,
                 depth = 5):
        super().__init__()
            
        self.patch_size_t = patch_size_t
        
       
        
        self.n_coeff = ifft_layer.get_input_length(K,dim,patch_size_t,pf=2)
        
        print("num coefficients: ",self.n_coeff)
        
        self.fft_layer = ifft_layer(
                         in_channels,
                         patch_size_t,
                         dim,
                         K)
        
        self.encoder = simple_ND_Encoder(
                 in_channels=in_channels,
                 out_channels=out_channels*self.n_coeff*2,
                 patch_size_t=patch_size_t,
                 feat_fun = feat_fun,
                 downscale = downscale, # or "down_k2"
                 dim = dim,
                 depth = depth)
        
        
    def forward(self,x_in,scale):        
        dev = x_in.device
        
        coeffs = self.encoder(x_in)
            
        delta = self.fft_layer(coeffs)
            
        return delta#*self.patch_size_t.to(dev)[None,:,None,None,None]





class affine_reg_net_simple(nn.Module):
    def __init__(self,
                 in_channels,
                 patch_size_t,
                 feat_fun = lambda d : 32*(d+1),
                 downscale = "down_k3", # or "down_k2"
                 mode = "3x3",
                 dim = 2,
                 depth = 5):
        super().__init__()
            
        
        self.mode = mode
        
        self.encoder = simple_ND_Encoder(
                 in_channels=in_channels,
                 out_channels=(dim*dim+dim),
                 patch_size_t=patch_size_t,
                 feat_fun = feat_fun,
                 downscale = downscale, # or "down_k2"
                 dim = dim,
                 depth = depth)
        
        if mode=="3x3":
            nn.init.xavier_normal_(self.encoder.model_dict["out"].conv.weight)
            init_mat = torch.zeros([dim+1,dim])
            init_mat[:dim,:dim] = torch.diag_embed(torch.ones(3))*10
            self.encoder.model_dict["out"].conv.bias = torch.nn.Parameter(init_mat.reshape([-1]))
            
        print("affine mode :",mode)  
        
    def forward(self,x_in,scale):        
        
        patch_size = self.encoder.patch_size_t
        
        dim = self.encoder.dim
        dev = x_in.device
        
        affine_params = self.encoder(x_in)
        
        bs = affine_params.shape[0]
        unit_grid = tls.create_grid(patch_size,device=dev)
        unit_grid_c = tls.create_grid(patch_size,device=dev,cat_tail=False)
        
        
        alpha_A = 0.25
        alpha_t = 0.1
        
        
        if self.mode == "4x4_mexp":
            A_4x4 = torch.zeros([bs,dim+1,dim+1],device=dev)

            A_4x4[:,-1,-1] = 1
            A_4x4[...,:dim] = affine_params.reshape([bs,dim+1,dim])     
            
            A = tls.my_mat_exp(alpha_A*A_4x4[:,None,None,None,...],10)[:,0,0,0,...]
  
            A_ = A[...,:dim,:dim]
            t_ = A[...,-1,:dim][...,None,None,None]
    
            delta = tls.mm_A_l2c(unit_grid[None,...]-0.5,A_)+0.5 + alpha_t*t_ -  unit_grid_c[None,...]
        elif self.mode == "3x3":
            alpha_A = 0.1
            alpha_t = 0.1
            A_ = (alpha_A*affine_params[:,:dim*dim,0,0,0].reshape([bs,dim,dim]))    
            t = affine_params[:,dim*dim:,...]
            
            delta = tls.mm_A_l2c(unit_grid[None,...]-0.5,A_)+0.5 + alpha_t*t -  unit_grid_c[None,...]
        elif self.mode == "3x3_mexp":
            alpha_A = 0.25
            alpha_t = 0.1
            A_ = tls.my_mat_exp(alpha_A*affine_params[:,:dim*dim,0,0,0].reshape([bs,1,1,1,dim,dim]),10)[:,0,0,0,...]    
            t = affine_params[:,dim*dim:,...]
            
            delta = tls.mm_A_l2c(unit_grid[None,...]-0.5,A_)+0.5 + alpha_t*t -  unit_grid_c[None,...]
        else:
            raise(NotImplementedError())
            
        #assert(dim==3)
        #if dim == 3:
        #    #A_ = torch.matrix_exp(alpha_A*affine_params[:,:dim*dim,0,0,0].reshape([bs,dim,dim]))    
        #    A_ = (alpha_A*affine_params[:,:dim*dim,0,0,0].reshape([bs,dim,dim]))    
        #    t = affine_params[:,dim*dim:,...]
        #else:
        #    assert(False)
        #delta = tls.mm_A_l2c(unit_grid[None,...]-0.5,A_)+0.5 + alpha_t*t -  unit_grid_c[None,...]
            
        return delta*patch_size.to(dev)[None,:,None,None,None]     
    
    
    


class affine_reg_net(nn.Module):
    def __init__(self,
                 in_channels,
                 patch_size_t,
                 feat_fun = lambda d : 32*(d+1),
                 downscale = "down_k3", # or "down_k2"
                 dim = 2,
                 depth = 5,
                 grid_res = 1,
                 pyramid = True,
                 global_weight_norm = False,
                 mode="mexp_inter",
                # output_act = 'LeakyReLU',
                # output_norm = 'BatchNorm'
                ):
        super().__init__()
            
        self.grid_res = grid_res
        self.pyramid = pyramid
        self.mode = mode
        
        num_affine = 0
        
        if mode =="multi_grid":
            self.A_w = []
            for g in range(1,grid_res+1):
                num_affine += g**dim
                w,c = self.create_weights(g,patch_size_t,False)
                self.A_w += [[w,c]]
                #self.A_w += [self.create_weights(g,patch_size_t,False)]
        elif mode == "inter_mexp" and False:
            grid_size = [9,9,9]
            for g in range(1,grid_res+1):
                    num_affine += g**dim
                    if g == 1:
                        self.A_w,_ = self.create_weights(g,grid_size,global_weight_norm )
                    else:
                        #self.A_w = torch.cat([self.A_w,self.create_weights(g,patch_size_t,global_weight_norm )],dim=0)
                        tmp,_ = self.create_weights(g,grid_size,global_weight_norm )
                        self.A_w = torch.cat([self.A_w,tmp],dim=0)
            self.up = torch.nn.Upsample(size=patch_size_t.tolist(), align_corners=True,mode='trilinear')
        else:
            if pyramid:
                for g in range(1,grid_res+1):
                    num_affine += g**dim
                    if g == 1:
                        self.A_w,_ = self.create_weights(g,patch_size_t,global_weight_norm )
                    else:
                        #self.A_w = torch.cat([self.A_w,self.create_weights(g,patch_size_t,global_weight_norm )],dim=0)
                        tmp,_ = self.create_weights(g,patch_size_t,global_weight_norm )
                        self.A_w = torch.cat([self.A_w,tmp],dim=0)
                self.A_w /= self.A_w.sum(dim=0,keepdim=True)
            else:
                    num_affine = grid_res**dim
                    self.A_w,_ = self.create_weights(grid_res,patch_size_t)
        #self.A_w = self.A_w.permute([3,0,1,2])

       #self.up = torch.nn.Upsample(size=patch_size_t.tolist(), align_corners=True,mode='trilinear')
                 
            
        self.num_affine = num_affine
        
        self.encoder = simple_ND_Encoder(
                 in_channels=in_channels,
                 out_channels=(dim*dim+dim)*num_affine,#grid_res**dim,
                 patch_size_t=patch_size_t,
                 feat_fun = feat_fun,
                 downscale = downscale, # or "down_k2"
                 dim = dim,
                 depth = depth,
                # output_act =output_act,
                #output_norm = output_norm
                )
        
        
        
    def create_weights(self,
                       grid_res,
                       p_size,
                       global_weight_norm ):
        dev = "cpu"
        g = grid_res
        g_size = [g,g,g]
        support = tls.create_grid(g_size,device=dev,cat_tail=True)
        support = support * (g-1)/(g+1) + 1/(g+1)

        #p_size = [32,32,32]
        grid = tls.create_grid(p_size,device=dev,cat_tail=True)
        

        x1 = support.reshape([g**3,3])
        x2 = grid.reshape([p_size[0]*p_size[1]*p_size[2],3])
        dist = torch.cdist(x1,x2).reshape([g**3,p_size[0],p_size[1],p_size[2]])
        s = (1/g)**2
        w = torch.exp(-dist**2/s)#+0.1
        if not global_weight_norm:
            w /= w.sum(dim=0,keepdim=True)
        return w, support       
        
    def forward(self,x_in):        
        
        patch_size = self.encoder.patch_size_t
        
        dim = self.encoder.dim
        dev = x_in.device
        
        grid_res = self.grid_res
        num_affine = self.num_affine 
        num_support = grid_res**dim
        self.affine_params = self.encoder(x_in)

      #  print(affine_params.amin(),"  ",affine_params.amax())
        
        bs = self.affine_params.shape[0]
        
        unit_grid = tls.create_grid(patch_size,device=dev)
        
        unit_grid_c = tls.create_grid(patch_size,device=dev,cat_tail=False)
        
        if self.mode == "multi_grid":
            for a in range(len(self.A_w)):
                for b in range(2):
                    if self.A_w[a][b].device != dev:
                        self.A_w[a][b] = self.A_w[a][b].to(device=dev)

                
        else:
            if self.A_w.device != dev:
                self.A_w = self.A_w.to(device=dev)
        
        alpha_A = 0.25
        alpha_t = 0.1
        
        
        if grid_res >= 1:
            
            
            
            if self.mode == "mexp_inter":
                A_ = torch.matrix_exp(0.25*self.affine_params[:,:dim*dim*num_affine].reshape([bs*num_affine,dim,dim]))
                t = self.affine_params[:,dim*dim*num_affine:,...]
                
                #tmp = tls.mm(unit_grid[...,None,:],A_[:,None,None,None,...]).reshape([bs,num_affine]+patch_size.tolist()+[3])
                tmp =  tls.mm_A_l2c(unit_grid[None,...]-0.5,A_).reshape([bs,num_affine,3]+patch_size.tolist())+0.5 + 0.1*t.reshape([bs,num_affine,3,1,1,1])
                delta = (tmp*self.A_w[None,:,None,...]).sum(dim=1) -  unit_grid_c[None,...]
            
            elif self.mode == "inter_mexp":     
                if True:

                    alpha_A = 0.25
                    alpha_t = 1.0
        
                  #  print("uhhh")
                    #tmp1 = torch.tanh(affine_params.reshape([bs,num_affine,dim*dim+dim]))
                    tmp1 = self.affine_params.reshape([bs,num_affine,dim*dim+dim])

                   # print(tmp1.amin(),"  ",tmp1.mean(),"  ",tmp1.median(),"  ",tmp1.amax())
                    #A_t_field = (self.A_w[None,:,...,None]*tmp[:,:,None,None,None,...]).sum(dim=1)
                    A_t_field = (self.A_w[None,:,...,None]*tmp1[:,:,None,None,None,...]).sum(dim=1)
                    shape_ = list(A_t_field.shape)
                    #shape_[-1] = dim*dim
                    self.A_field = (alpha_A)*A_t_field[...,:dim*dim].reshape(shape_[:-1]+[dim,dim])
                    self.t_field = A_t_field[...,dim*dim:].permute([0,4,1,2,3])
                    #A_ = torch.matrix_exp(alpha_A*A_field)
                    #tmp2 = (alpha_A/num_affine)*A_field
#                    tmp2 = A_field
                    #tmp2 = A_field
                    #print(tmp2.shape)
                    self.wtf_in = self.A_field
                   # print("guelle")
                    #A_ = torch.matrix_exp(self.A_field)
                    #A_ = tls.my_mat_exp_2(self.A_field,10)
                    A_ = tls.my_mat_exp(self.A_field,10)
                    #A_ = tls.my_mat_exp_2(self.A_field,10)
                    
                    
                   # print("golle")
                    #self.wtf_out = A_

                    affine_grid = unit_grid
                    #affine_grid = tls.create_grid([9,9,9],device=dev)
                    tmp3 = torch.einsum('btuvjk,btuvkl->bltuvj',affine_grid[None,...,None,:]-0.5,A_)[...,0] +0.5 + alpha_t*self.t_field
                    #tmp = self.up(tmp3*((9./32)**dim)
                    tmp = tmp3
                    delta = tmp -   unit_grid_c[None,...]
                   # print("ahhh")
                    #self.delta = delta
                else:
                    tmp = self.affine_params.reshape([bs,num_affine,dim*dim+dim])
                    A_t_field = (self.A_w[None,:,...,None]*tmp[:,:,None,None,None,...]).sum(dim=1)
                    shape_ = list(A_t_field.shape)
                    #shape_[-1] = dim*dim
                    A_field = A_t_field[...,:dim*dim].reshape(shape_[:-1]+[dim,dim])
                    t_field = A_t_field[...,dim*dim:].permute([0,4,1,2,3])
                    A_ = torch.matrix_exp(alpha_A*A_field)
                    
                    tmp = torch.einsum('btuvjk,btuvkl->bltuvj',unit_grid[None,...,None,:]-0.5,A_)[...,0] +0.5 + alpha_t*t_field 
                    delta = tmp -   unit_grid_c[None,...]
                    
                
            elif self.mode == "multi_grid":
                offset = 0
                pos_updates = []
                for g in range(0,self.grid_res):
                    num_affine_ = (g+1)**dim
                    coeff_start_A = (offset)*dim*dim
                    coeff_end_A = (offset + num_affine_)*dim*dim
                    
                    coeff_t_offset = num_affine*dim*dim
                    coeff_start_t = coeff_t_offset + (offset)*dim
                    coeff_end_t = coeff_t_offset + (offset + num_affine_)*dim
                    
                   # print("A: {} {}".format(coeff_start_A,coeff_end_A))
                   # print("t: {} {}".format(coeff_start_t,coeff_end_t))
                    
                    A_ = torch.matrix_exp(alpha_A*self.affine_params[:,coeff_start_A:coeff_end_A].reshape([bs*num_affine_,dim,dim]))
                    t = self.affine_params[:,coeff_start_t:coeff_end_t,...]
                    
                    x_ = None
                    if g == 0:
                        x_ = unit_grid_c[None,None,None,...]
                    else:
                        x_ = pos_updates[-1][:,None,None,...]
                        
                   # print("x: {}".format(x_.shape))
                    
                    offsets = self.A_w[g][1].reshape([num_affine_,3])[None,:,None,:,None,None,None]
                    
                    tmp_c = (x_-offsets)
                    tmp_A = torch.einsum('bgikxyz,bgopqkl->bgilxyz', tmp_c, A_.reshape([bs,num_affine_,1,1,1,dim,dim]))[:,:,0,...]
                    tmp_At = tmp_A+offsets[:,:,0,...] + alpha_t*t.reshape([bs,num_affine_,3,1,1,1])
                    
                    #tmp_A = torch.einsum('bfikxyz,bgopqkl->bgilxyz', x_-0.5, A_.reshape([bs,num_affine_,1,1,1,dim,dim]))[:,:,0,...]
                    #tmp_At = tmp_A+0.5 + alpha_t*t.reshape([bs,num_affine_,3,1,1,1])
                    
                    #tmp =  tls.mm_A_l2c(x_-0.5,A_).reshape([bs,num_affine_,3]+patch_size.tolist())+0.5 + 0.1*t.reshape([bs,num_affine_,3,1,1,1])
                    
                    #intermediate_deltas[g] = (tmp*self.A_w[g][None,:,None,...]).sum(dim=1) -  unit_grid_c[None,...]
                    pos_updates += [(tmp_At*self.A_w[g][0][None,:,None,...]).sum(dim=1) ]
                    
                   # print((pos_updates[-1] - unit_grid_c[None,...]).abs().sum())
                    offset  += num_affine_
                
                delta = pos_updates[-1] - unit_grid_c[None,...]
                    
               
        else:
            assert(dim==3)
            if dim == 3:
                #A_ = torch.matrix_exp(0.25*affine_params[:,:dim*dim,0,0,0].reshape([bs,num_support,dim,dim]))
                A_ = torch.matrix_exp(0.25*self.affine_params[:,:dim*dim,0,0,0].reshape([bs,dim,dim]))    
                t = self.affine_params[:,dim*dim:,...]
                #t = affine_params[:,num_support*dim*dim:,...].reshape([bs,num_support*dim,1,1,1])
            else:
                assert(False)
            #delta = tls.mm_A_l2c(unit_grid[None,...]-0.5,A_[:,0,...])+0.5 +0.1*t[:,0,...] -  unit_grid_c[None,...]
            delta = tls.mm_A_l2c(unit_grid[None,...]-0.5,A_)+0.5 +0.1*t -  unit_grid_c[None,...]
            
        return delta     




class affine_reg_net_4x4(nn.Module):
    def __init__(self,
                 in_channels,
                 patch_size_t,
                 feat_fun = lambda d : 32*(d+1),
                 downscale = "down_k3", # or "down_k2"
                 dim = 2,
                 depth = 5,
                 grid_res = 1,
                 pyramid = True,
                 global_weight_norm = False,
                 mode=None):
        super().__init__()
            
        self.debug = [-1]
        self.debug_data = {}
        
        self.grid_res = grid_res
        self.pyramid = pyramid
        self.mode = mode
        
        num_affine = 0
        
        
        self.support = {}
        
        if pyramid:
            for g in range(1,grid_res+1):
                num_affine += g**dim
                if g == 1:
                    self.A_w,self.support[g] = self.create_weights(g,patch_size_t,global_weight_norm )
                else:
                    #self.A_w = torch.cat([self.A_w,self.create_weights(g,patch_size_t,global_weight_norm )],dim=0)
                    tmp,self.support[g] = self.create_weights(g,patch_size_t,global_weight_norm )
                    self.A_w = torch.cat([self.A_w,tmp],dim=0)
            self.A_w /= self.A_w.sum(dim=0,keepdim=True)
        else:
                num_affine = grid_res**dim
                self.A_w,self.support[1] = self.create_weights(grid_res,patch_size_t,global_weight_norm)
      
            
        self.num_affine = num_affine
        
        self.encoder = simple_ND_Encoder(
                 in_channels=in_channels,
                 out_channels=(dim*dim+dim)*num_affine,#grid_res**dim,
                 patch_size_t=patch_size_t,
                 feat_fun = feat_fun,
                 downscale = downscale, # or "down_k2"
                 dim = dim,
                 depth = depth)
        
        
        self.up = torch.nn.Upsample(size=patch_size_t.tolist(), align_corners=True,mode='trilinear')
        
    def create_weights(self,
                       grid_res,
                       p_size,
                       global_weight_norm ):
        dev = "cpu"
        g = grid_res
        g_size = [g,g,g]
        support = tls.create_grid(g_size,device=dev,cat_tail=True)
        support = support * (g-1)/(g+1) + 1/(g+1)

        #p_size = [32,32,32]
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
        
        #print(scale)
        patch_size = self.encoder.patch_size_t
        
        dim = self.encoder.dim
        dev = x_in.device
        
        grid_res = self.grid_res
        num_affine = self.num_affine 
        #num_support = grid_res**dim
        affine_params = self.encoder(x_in)
        
        bs = affine_params.shape[0]
        #unit_grid = tls.create_grid(patch_size,device=dev)
        unit_grid_c = tls.create_grid(patch_size,device=dev,cat_tail=False)
        
        if self.A_w.device != dev:
            self.A_w = self.A_w.to(device=dev)
        
        alpha_A = 0.25
        alpha_t = 0.1
        
        #patch_center = (patch_size/2.0).to(dev)
        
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
        
        #tmp = torch.einsum('btuvjk,btuvkl->bltuvj',unit_grid[None,...,None,:]-0.5,A_)[...,0] +0.5 + alpha_t*t_
        #tmp = torch.einsum('btuvjk,btuvkl->bltuvj',unit_grid[None,...,None,:]-0.5,A_)[...,0] +0.5 + alpha_t*t_
        tmp = torch.einsum('bjktuv,btuvkl->bltuvj',unit_grid_c[None,None,:,...]-0.5,A_)[...,0] +0.5 + alpha_t*t_
        #print("_____")
        #print(unit_grid_c.shape)
        #print("min ",unit_grid_c.amin(dim=(1,2,3))," max ",unit_grid_c.amax(dim=(1,2,3)))
        #print("min ",tmp.amin(dim=(0,2,3,4))," max ",tmp.amax(dim=(0,2,3,4)))
        delta = tmp -   unit_grid_c[None,...]
        
        if scale[0] in self.debug:
            #print("min ",tmp.amin(dim=(0,2,3,4))," max ",tmp.amax(dim=(0,2,3,4)))
            #tmp = torch.zeros([bs,1,patch_size],device=dev)
            
            self.debug_data[scale[0]] = {
                "t_":alpha_t+t_.clone(),
                "A_field":A.clone(),
                "min_":tmp.amin(dim=(0,2,3,4)),
                "max_":tmp.amax(dim=(0,2,3,4)),
                }
            
        return delta*patch_size.to(dev)[None,:,None,None,None]


class affine_reg_net_old2(nn.Module):
    def __init__(self,
                 in_channels,
                 patch_size_t,
                 feat_fun = lambda d : 32*(d+1),
                 downscale = "down_k3", # or "down_k2"
                 dim = 2,
                 depth = 5,
                 grid_res = 1,
                 pyramid = True,
                 global_weight_norm = False,
                 mode="mexp_inter"):
        super().__init__()

       
        
            
        self.grid_res = grid_res
        self.pyramid = pyramid
        self.mode = mode
        
        num_affine = 0
        if pyramid:
            for g in range(1,grid_res+1):
                num_affine += g**dim
                if g == 1:
                    self.A_w = self.create_weights(g,patch_size_t,global_weight_norm )
                else:
                    self.A_w = torch.cat([self.A_w,self.create_weights(g,patch_size_t,global_weight_norm )],dim=0)
            self.A_w /= self.A_w.sum(dim=0,keepdim=True)
        else:
                num_affine = grid_res**dim
                self.A_w = self.create_weights(grid_res,patch_size_t)
        #self.A_w = self.A_w.permute([3,0,1,2])
            
        self.num_affine = num_affine
        
        self.encoder = simple_ND_Encoder(
                 in_channels=in_channels,
                 out_channels=(dim*dim+dim)*num_affine,#grid_res**dim,
                 patch_size_t=patch_size_t,
                 feat_fun = feat_fun,
                 downscale = downscale, # or "down_k2"
                 dim = dim,
                 depth = depth)
        
        
        self.up = torch.nn.Upsample(size=patch_size_t.tolist(), align_corners=True,mode='trilinear')
        
    def create_weights(self,
                       grid_res,
                       p_size,
                       global_weight_norm ):
        dev = "cpu"
        g = grid_res
        g_size = [g,g,g]
        support = tls.create_grid(g_size,device=dev,cat_tail=True)
        support = support * (g-1)/(g+1) + 1/(g+1)

        #p_size = [32,32,32]
        grid = tls.create_grid(p_size,device=dev,cat_tail=True)
        

        x1 = support.reshape([g**3,3])
        x2 = grid.reshape([p_size[0]*p_size[1]*p_size[2],3])
        dist = torch.cdist(x1,x2).reshape([g**3,p_size[0],p_size[1],p_size[2]])
        s = (1/g)**2
        w = torch.exp(-dist**2/s)
        if not global_weight_norm:
            w /= w.sum(dim=0,keepdim=True)
        return w        
        
    def forward(self,x_in):        
        print("WTF")
        patch_size = self.encoder.patch_size_t
        
        dim = self.encoder.dim
        dev = x_in.device
        
        grid_res = self.grid_res
        num_affine = self.num_affine 
        num_support = grid_res**dim
        affine_params = self.encoder(x_in)
        
        bs = affine_params.shape[0]
        unit_grid = tls.create_grid(patch_size,device=dev)
        unit_grid_c = tls.create_grid(patch_size,device=dev,cat_tail=False)
        
        if self.A_w.device != dev:
            self.A_w = self.A_w.to(device=dev)
        
        alpha_A = 0.25
        alpha_t = 0.1


        if  grid_res>= 1:
            
            if self.mode == "mexp_inter":
                A_ = torch.matrix_exp(0.25*affine_params[:,:dim*dim*num_affine].reshape([bs*num_affine,dim,dim]))
                t = affine_params[:,dim*dim*num_affine:,...]
                
                #tmp = tls.mm(unit_grid[...,None,:],A_[:,None,None,None,...]).reshape([bs,num_affine]+patch_size.tolist()+[3])
                tmp =  tls.mm_A_l2c(unit_grid[None,...]-0.5,A_).reshape([bs,num_affine,3]+patch_size.tolist())+0.5 + 0.1*t.reshape([bs,num_affine,3,1,1,1])
                delta = (tmp*self.A_w[None,:,None,...]).sum(dim=1) -  unit_grid_c[None,...]
            
            elif self.mode == "inter_mexp":          


                    tmp = affine_params.reshape([bs,num_affine,dim*dim+dim])
                    A_t_field = (self.A_w[None,:,...,None]*tmp[:,:,None,None,None,...]).sum(dim=1)
                    shape_ = list(A_t_field.shape)
                    #shape_[-1] = dim*dim
                    A_field = A_t_field[...,:dim*dim].reshape(shape_[:-1]+[dim,dim])
                    t_field = A_t_field[...,dim*dim:].permute([0,4,1,2,3])
                    #A_ = torch.matrix_exp(alpha_A*A_field)
                    A_ = torch.matrix_exp(alpha_A*A_field)
                    
                    
                    tmp = torch.einsum('btuvjk,btuvkl->bltuvj',unit_grid[None,...,None,:]-0.5,A_)[...,0] +0.5 + alpha_t*t_field 
                    delta = tmp -   unit_grid_c[None,...]
               
        else:
            assert(dim==3)
            if dim == 3:
                #A_ = torch.matrix_exp(0.25*affine_params[:,:dim*dim,0,0,0].reshape([bs,num_support,dim,dim]))
                A_ = torch.matrix_exp(0.25*affine_params[:,:dim*dim,0,0,0].reshape([bs,dim,dim]))    
                t = affine_params[:,dim*dim:,...]
                #t = affine_params[:,num_support*dim*dim:,...].reshape([bs,num_support*dim,1,1,1])
            else:
                assert(False)
            #delta = tls.mm_A_l2c(unit_grid[None,...]-0.5,A_[:,0,...])+0.5 +0.1*t[:,0,...] -  unit_grid_c[None,...]
            delta = tls.mm_A_l2c(unit_grid[None,...]-0.5,A_)+0.5 +0.1*t -  unit_grid_c[None,...]
            
        return delta    

class affine_reg_net_old(nn.Module):
    def __init__(self,
                 in_channels,
                 patch_size_t,
                 feat_fun = lambda d : 32*(d+1),
                 downscale = "down_k3", # or "down_k2"
                 dim = 2,
                 depth = 5,
                 grid_res = 1,
                 pyramid = True):
        super().__init__()
            
        self.grid_res = grid_res
        self.pyramid = pyramid
        
        num_affine = 0
        if pyramid:
            for g in range(1,grid_res+1):
                num_affine += g**dim
                if g == 1:
                    self.A_w = self.create_weights(g,patch_size_t)
                else:
                    self.A_w = torch.cat([self.A_w,self.create_weights(g,patch_size_t)],dim=0)
            self.A_w /= self.A_w.sum(dim=0,keepdim=True)
        else:
                num_affine = grid_res**dim
                self.A_w = self.create_weights(grid_res,patch_size_t)
        #self.A_w = self.A_w.permute([3,0,1,2])
            
        self.num_affine = num_affine
        
        self.encoder = simple_ND_Encoder(
                 in_channels=in_channels,
                 out_channels=(dim*dim+dim)*num_affine,#grid_res**dim,
                 patch_size_t=patch_size_t,
                 feat_fun = feat_fun,
                 downscale = downscale, # or "down_k2"
                 dim = dim,
                 depth = depth)
        
        
        self.up = torch.nn.Upsample(size=patch_size_t.tolist(), align_corners=True,mode='trilinear')
        
    def create_weights(self,
                       grid_res,
                       p_size):
        dev = "cpu"
        g = grid_res
        g_size = [g,g,g]
        support = tls.create_grid(g_size,device=dev,cat_tail=True)
        support = support * (g-1)/(g+1) + 1/(g+1)

        #p_size = [32,32,32]
        grid = tls.create_grid(p_size,device=dev,cat_tail=True)
        

        x1 = support.reshape([g**3,3])
        x2 = grid.reshape([p_size[0]*p_size[1]*p_size[2],3])
        dist = torch.cdist(x1,x2).reshape([g**3,p_size[0],p_size[1],p_size[2]])
        s = (1/g)**2
        w = torch.exp(-dist**2/s)
        w /= w.sum(dim=0,keepdim=True)
        return w        
        
    def forward(self,x_in):        
        
        patch_size = self.encoder.patch_size_t
        
        dim = self.encoder.dim
        dev = x_in.device
        
        grid_res = self.grid_res
        num_affine = self.num_affine 
        num_support = grid_res**dim
        affine_params = self.encoder(x_in)
        
        bs = affine_params.shape[0]
        unit_grid = tls.create_grid(patch_size,device=dev)
        unit_grid_c = tls.create_grid(patch_size,device=dev,cat_tail=False)
        
        if self.A_w.device != dev:
            self.A_w = self.A_w.to(device=dev)
        
        alpha_A = 0.25
        alpha_t = 0.1
        
        
        if grid_res >= 1:
            
            A_ = torch.matrix_exp(0.25*affine_params[:,:dim*dim*num_affine].reshape([bs*num_affine,dim,dim]))
            t = affine_params[:,dim*dim*num_affine:,...]
            
            #tmp = tls.mm(unit_grid[...,None,:],A_[:,None,None,None,...]).reshape([bs,num_affine]+patch_size.tolist()+[3])
            tmp =  tls.mm_A_l2c(unit_grid[None,...]-0.5,A_).reshape([bs,num_affine,3]+patch_size.tolist())+0.5 + 0.1*t.reshape([bs,num_affine,3,1,1,1])
            delta = (tmp*self.A_w[None,:,None,...]).sum(dim=1) -  unit_grid_c[None,...]
           
        else:
            assert(dim==3)
            if dim == 3:
                #A_ = torch.matrix_exp(0.25*affine_params[:,:dim*dim,0,0,0].reshape([bs,num_support,dim,dim]))
                A_ = torch.matrix_exp(0.25*affine_params[:,:dim*dim,0,0,0].reshape([bs,dim,dim]))    
                t = affine_params[:,dim*dim:,...]
                #t = affine_params[:,num_support*dim*dim:,...].reshape([bs,num_support*dim,1,1,1])
            else:
                assert(False)
            #delta = tls.mm_A_l2c(unit_grid[None,...]-0.5,A_[:,0,...])+0.5 +0.1*t[:,0,...] -  unit_grid_c[None,...]
            delta = tls.mm_A_l2c(unit_grid[None,...]-0.5,A_)+0.5 +0.1*t -  unit_grid_c[None,...]
            
        return delta    

class affine_reg_net_gomi(nn.Module):
    def __init__(self,
                 in_channels,
                 patch_size_t,
                 feat_fun = lambda d : 32*(d+1),
                 downscale = "down_k3", # or "down_k2"
                 dim = 2,
                 depth = 5,
                 grid_res = 1,
                 pyramid = True):
        super().__init__()
            
        self.grid_res = grid_res
        self.pyramid = pyramid
        
        num_affine = 0
        if pyramid:
            for g in range(1,grid_res+1):
                num_affine += g**dim
        else:
                num_affine = grid_res**dim
            
        self.num_affine = num_affine
        
        self.encoder = simple_ND_Encoder(
                 in_channels=in_channels,
                 out_channels=(dim*dim+dim)*num_affine,#grid_res**dim,
                 patch_size_t=patch_size_t,
                 feat_fun = feat_fun,
                 downscale = downscale, # or "down_k2"
                 dim = dim,
                 depth = depth)
        
        
        self.up = torch.nn.Upsample(size=patch_size_t.tolist(), align_corners=True,mode='trilinear')
        
    def forward(self,x_in):        
        
        patch_size = self.encoder.patch_size_t
        
        dim = self.encoder.dim
        dev = x_in.device
        
        grid_res = self.grid_res
        num_affine = self.num_affine 
        num_support = grid_res**dim
        affine_params = self.encoder(x_in)
        
        bs = affine_params.shape[0]
        unit_grid = tls.create_grid(patch_size,device=dev)
        unit_grid_c = tls.create_grid(patch_size,device=dev,cat_tail=False)

        alpha_A = 0.25
        alpha_t = 0.1
        
        if grid_res >= 1:
            if not  self.pyramid:
                print("A")
                affine_params_img = self.up(affine_params.reshape([bs,dim*dim+dim,grid_res,grid_res,grid_res]))
                print("B")
                tmp = affine_params_img[:,:dim*dim,...].reshape([bs,dim,dim]+patch_size.tolist())
                print("C1")
                tmp2 = alpha_A*tmp.permute([0,3,4,5,1,2]).contiguous()
                print("C")
                A_ = torch.matrix_exp(tmp2)
                print("D")
                t = affine_params_img[:,dim*dim:,...].permute([0,2,3,4,1])
                print("C")
                delta = (tls.mm(unit_grid[...,None,:]-0.5,A_)+0.5 +alpha_t*t[...,None,:] -  unit_grid[None,...,None,:])[...,0,:].permute([0,4,1,2,3])
                print("F")

            else:
                g_start = 0
                for g in range(1,grid_res+1):

                    num_c = (dim*dim+dim) * g**dim
                    g_end = g_start + num_c 


                    if g == 1:
                        affine_params_img = self.up(affine_params[:,g_start:g_end,...].reshape([bs,dim*dim+dim,g,g,g]))
                    else:
                        affine_params_img += self.up(affine_params[:,g_start:g_end,...].reshape([bs,dim*dim+dim,g,g,g]))
                    g_start = g_end  #+1

                
            tmp = affine_params_img[:,:dim*dim,...].reshape([bs,dim,dim]+patch_size.tolist())
            tmp2 = tmp.permute([0,3,4,5,1,2]).contiguous()
            #print(tmp2.shape)
            #shape_out = tmp2.shape
            #shape_in = [tmp2.shape[0]*tmp2.shape[1]*tmp2.shape[2]*tmp2.shape[3],3,3]
            
            #A_ = torch.matrix_exp(alpha_A*tmp2.reshape(shape_in)).reshape(shape_out)
            A_ = torch.matrix_exp(alpha_A*tmp2)#.reshape(shape_out)
            #A_ = torch.matrix_exp(tmp2)#.reshape(shape_out)
            #print("WTF")
            t = affine_params_img[:,dim*dim:,...].permute([0,2,3,4,1])
            delta = (tls.mm(unit_grid[...,None,:]-0.5,A_)+0.5 +alpha_t*t[...,None,:] -  unit_grid[None,...,None,:])[...,0,:].permute([0,4,1,2,3])

        else:
            assert(dim==3)
            if dim == 3:
                #A_ = torch.matrix_exp(0.25*affine_params[:,:dim*dim,0,0,0].reshape([bs,num_support,dim,dim]))
                A_ = torch.matrix_exp(0.25*affine_params[:,:dim*dim,0,0,0].reshape([bs,dim,dim]))    
                t = affine_params[:,dim*dim:,...]
                #t = affine_params[:,num_support*dim*dim:,...].reshape([bs,num_support*dim,1,1,1])
            else:
                assert(False)
            #delta = tls.mm_A_l2c(unit_grid[None,...]-0.5,A_[:,0,...])+0.5 +0.1*t[:,0,...] -  unit_grid_c[None,...]
            delta = tls.mm_A_l2c(unit_grid[None,...]-0.5,A_)+0.5 +0.1*t -  unit_grid_c[None,...]
            
        return delta
    
    
    

class simple_ND_Regnet(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 patch_size_t,
                 feat_fun = lambda d : 32*(d+1),
                 time_embedding = False,
                 upscale = "upscale_conv",#"upscale_conv", # or "up"
                 downscale = "down_k3", # or "down_k2"
                 dim = 2,
                 encoder_steps = 5,
                 decoder_steps = 2,
                 use_all_outputs = False,
                 use_all_outputs_fact = 4):
        super().__init__()
        self.dim = dim
        self.encoder_steps = encoder_steps
        self.decoder_steps = decoder_steps
        self.use_all_outputs = use_all_outputs
        self.model_dict = nn.ModuleDict()
        
        

        self.patch_size_t = tls.tt(patch_size_t)
        
        print("simple_ND_Regnet")
        
        
        block = lambda cin,cout,btype,**kwargs : ConvBlock(dim,
                                              in_channels=cin,
                                              out_channels=cout,
                                              btype=btype,**kwargs)
        
        self.model_dict["IN"] = ND_OPS.Conv(dim,
                                              in_channels=in_channels,
                                              out_channels=feat_fun(0),
                                              kernel_size = 3,
                                              padding = 1,
                                              padding_mode = "zeros",
                                              bias = True)
        
        out_k_size = self.patch_size_t.clone()
        
        for d in range(self.encoder_steps):
          #  print("encoder:"+str(d))
            cin = feat_fun(d)
            cout = feat_fun(d)
            self.model_dict["enc"+str(d)] = block(cin,cout,"same")
            
            cin = feat_fun(d)
            cout = feat_fun(d+1)
            self.model_dict["down"+str(d)] = block(cin,cout,downscale)
            out_k_size //= 2
            
      
        out_k_size2 = out_k_size.clone()
        
        num_all_outputs = 1
        for d_ in range(self.decoder_steps):
            d = self.encoder_steps - d_ - 1
          #  print("decoder:"+str(d))
            cin = feat_fun(d+1)
            cout = feat_fun(d)
            self.model_dict["up"+str(d)] = block(cin,cout,upscale)
            
            
            cin = feat_fun(d)
            cout = feat_fun(d)
            self.model_dict["dec"+str(d)] = block(cin,cout,"same")
            
            if use_all_outputs:
                cout = out_channels * use_all_outputs_fact
                self.model_dict["out"+str(d)] = block(cin,cout,"same",kernel_size=1,padding=0,act="Identity")
                num_all_outputs += 1
               # print("out"+str(d))
            out_k_size2 *= 2
            
            
        
        if not use_all_outputs:
            cin = feat_fun(d)    
            cout = out_channels
        else:
            cout = out_channels * use_all_outputs_fact
            cin = feat_fun(self.encoder_steps)
            # for the bottleneck output
#            self.model_dict["out"+str(self.encoder_steps-1)] = block(cin,cout,"same",kernel_size=1,padding=0,act="Identity")
 #           print("out"+str(self.encoder_steps-1))
            self.model_dict["out"+str(self.encoder_steps)] = block(cin,cout,"same",kernel_size=1,padding=0,act="Identity")
          #  print("out"+str(self.encoder_steps))
            cin = out_channels * use_all_outputs_fact# * num_all_outputs
            cout = out_channels
            
            
            
            
        self.model_dict["out"] = block(cin,cout,"same",kernel_size=1,padding=0,act="Identity")
        
        
        
                    
        cin = feat_fun(self.encoder_steps)
        cout = feat_fun(self.encoder_steps)
        self.model_dict["bottleneck"] = block(cin,cout,"same",kernel_size=1,padding=0)
        
        print("bottleneck patch size: {} and features: {}".format(out_k_size,cout))
        
        
        if self.decoder_steps != self.encoder_steps or use_all_outputs:
            self.upsample = torch.nn.Upsample(self.patch_size_t.tolist(),mode='bilinear' if dim == 2 else 'trilinear',align_corners=True)
            self.up_factor = (out_k_size2[0]/self.patch_size_t[0])**dim
            print("patchsize before upscaling : {}, weight {}".format(out_k_size2,self.up_factor))
        
        
        
    def forward(self,x_in,scale):
        
        tensors = {}
        x_in = self.model_dict["IN"](x_in)
        for d in range(self.encoder_steps):
            key = "enc"+str(d)
            x_in = x_in if d == 0 else tensors["down"+str(d-1)]
            tensors[key] = self.model_dict[key](x_in)

            key = "down"+str(d)
            x_in = tensors["enc"+str(d)]
            tensors[key] = self.model_dict[key](x_in)
                
        
        tensors["bottleneck"] = self.model_dict["bottleneck"](tensors["down"+str(self.encoder_steps-1)])
        #collect_all_outs = []
        collect_all_outs = None
        
        for d_ in range(self.decoder_steps):
            d = self.encoder_steps - d_ - 1
            key = "up"+str(d)
            if d_ == 0:
                x_in = tensors["bottleneck"]
            else:
                x_in = tensors["dec"+str(d+1)]
                    
            tensors[key] = self.model_dict[key](x_in)
            key = "dec"+str(d)
            x_in = tensors["up"+str(d)]
            
            tensors[key] = self.model_dict[key](x_in)
            
            if self.use_all_outputs:
                x_in = tensors[key]
                key = "out"+str(d)
               # print(key)
                tensors[key] = self.upsample(self.model_dict[key](x_in))    
                #collect_all_outs += [tensors[key]]
               # print(tensors[key].shape)
                if collect_all_outs is None:
                        collect_all_outs = tensors[key]
                else:
                        collect_all_outs = collect_all_outs + tensors[key]
                #collect_all_outs
        
        
        if self.use_all_outputs:
#            key = "out"+str(self.encoder_steps-1)
            key = "out"+str(self.encoder_steps)
            tensors[key] = self.upsample(self.model_dict[key](tensors["bottleneck"]))
           # print(tensors[key].shape)
        
            collect_all_outs = collect_all_outs + tensors[key]
            #collect_all_outs += [tensors[key]]
            
        if self.use_all_outputs:
            #y = self.model_dict["out"](torch.sum(torch.cat(collect_all_outs,dim=1)))
            y = self.model_dict["out"](collect_all_outs)
        else:
            if self.decoder_steps != self.encoder_steps:
                tmp = tensors["dec"+str(d)]
                y_upscaled = self.upsample(tmp)
                
                return self.model_dict["out"](y_upscaled)
            y = self.model_dict["out"](tensors["dec"+str(d)])
    
        
        return y    
    
        if False:
            y = self.model_dict["out"](tensors["dec"+str(d)])
            # print(y.shape)
            if self.decoder_steps != self.encoder_steps:
                return self.upsample(y)*self.up_factor
            return y    
       
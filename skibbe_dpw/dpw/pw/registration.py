from monai.losses import GlobalMutualInformationLoss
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
#from .networks import simple_ND_UNET,simple_ND_Encoder,simple_ND_Regnet
import torch.nn.functional as F
from .layers import ND_OPS


        
        
        


def compute_linear_projection(coordinates,delta=None,absolute=None):
    
    coordinates_ = coordinates.detach().clone()
    
    if absolute is not None:
        assert(delta is None)
        coordinates_estimate = absolute.detach().clone()
    else:
        delta_ = delta.detach().clone()
        shape = coordinates_.shape
        coordinates_estimate = coordinates_ + delta_
    #coordinates_estimate.shape
    mshape = [coordinates.shape[0],coordinates.shape[1],coordinates.shape[2]*coordinates.shape[3]*coordinates.shape[4]]
    X = coordinates_.reshape(mshape)#.clone()
    Y = coordinates_estimate.reshape(mshape)#.clone()
    Xt = torch.transpose(X,1,2)
    Yt = torch.transpose(Y,1,2)
    #print(Xt.shape)
    shape_ = list(Xt.shape)
    shape_[2] = 1
    Xt = torch.cat([Xt,torch.ones(shape_,device=Xt.device)],dim=2)
    Yt = torch.cat([Yt,torch.ones(shape_,device=Xt.device)],dim=2)
    result = torch.linalg.lstsq(Xt.view(Xt.shape[0]*Xt.shape[1],Xt.shape[2]),
                                Yt.view(Xt.shape[0]*Xt.shape[1],Xt.shape[2]))
    
    A = result.solution.detach().clone()
   # print(result.solution[0,...])
    Yt_ = torch.matmul(Xt,A).transpose(1,2)
#    print(Yt_[0,:,50])
   # print("WTF")
    return Yt_[:,:3,:].reshape(shape),A






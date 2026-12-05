


import math
import random
import sys
import os
import copy
import types
import nibabel as nib
import numpy as np
import glob

import torch


import argparse


parser = argparse.ArgumentParser(description="")
parser.add_argument("--mid",type=str,required=True)
parser.add_argument("--mid_backlit",type=str,default="same")
parser.add_argument("--gene",type=str,required=True)
parser.add_argument("--output_file",type=str,required=True)
parser.add_argument("--warp",type=str,default="INR/stack/warp_g.tar.gz")
parser.add_argument("--RGB",action='store_false')
parser.add_argument("--no_padding",action='store_true')
parser.add_argument("--no_padding_scale",type=float,default=2.0)
args = parser.parse_args()

#%%

trafos = '/disk/skibbe/DATA/ISH_nora_adult/database/ISH/'
charissa_db = '/disk/charissa/ISH_reg_pipeline/data/'
charissa_seg_db = '/disk/charissa/ISH_reg_pipeline/segs2024/0probabilities/'


#MID_nora="R08_0450_02_gene"
#MID = "_".join(MID_nora.split("_")[:2])
#gene = "_".join(MID_nora.split("_")[2:])

warp = args.warp
RGB = args.RGB
MID = args.mid
gene = args.gene
output_file = args.output_file
is_gene = "gene" in gene

MID_nora = MID+"_"+gene
TRAFO_MID = MID if (args.mid_backlit == "same") else args.mid_backlit

print("MID : ",MID)
print("gene : ",gene,"  -> ",("gene" if is_gene else "backlit"))
print("MID_nora : ",MID_nora)
print("TRAFO_MID : ",TRAFO_MID)
print("RGB : ",RGB)
print("output file : ",output_file)
print("warp : ",warp)

trafo = trafos + TRAFO_MID + "/"+warp



moving_folder = charissa_seg_db+"/"+MID+"/"+gene+"_state3/"
warp_torch = torch.load(trafo)


ref_fn = "/disk/skibbe/DATA/ISH_nora_adult/database/template/STPT/new_ref_bl.nii"
THE_AFFINE = nib.load(ref_fn).affine
THE_SHAPE = nib.load(ref_fn).shape

if args.no_padding:
    scale = args.no_padding_scale
    warp_torch_ = torch.nn.functional.interpolate(warp_torch.permute([0,4,1,2,3]),scale_factor=[scale,1,scale],mode="trilinear").permute([0,2,3,4,1])
else:
    warp_torch_ = warp_torch


sections = glob.glob(moving_folder+"/imgRGB_*.nii.gz")
sections.sort(reverse=True)


if RGB:
    for indx,s in enumerate(sections):
        section_R = torch.tensor(nib.load(s.replace("img_","imgR_")).get_fdata(dtype=np.float32))
        section_G = torch.tensor(nib.load(s.replace("img_","imgG_")).get_fdata(dtype=np.float32))
        section_B = torch.tensor(nib.load(s.replace("img_","imgB_")).get_fdata(dtype=np.float32))
        if indx == 0:
            shape_2D = section_R.shape
            img3D = torch.zeros([3,shape_2D[1],len(sections),shape_2D[0]])
        img3D[0,:,indx,:] = section_R.rot90(-1)
        img3D[1,:,indx,:] = section_G.rot90(-1)
        img3D[2,:,indx,:] = section_B.rot90(-1)
    
    
    img3D_warped = torch.nn.functional.grid_sample(
                              img3D[None,...],
                              warp_torch_,
                              mode = "bilinear",
                              padding_mode = "border",
                              align_corners=True)[0,...]
else:
    for indx,s in enumerate(sections):
        section = torch.tensor(nib.load(s).get_fdata(dtype=np.float32))
        if indx == 0:
            shape_2D = section.shape
            img3D = torch.zeros([shape_2D[1],len(sections),shape_2D[0]])
        img3D[:,indx,:] = section.rot90(-1)
    
    
    img3D_warped = torch.nn.functional.grid_sample(
                              img3D[None,None,...],
                              warp_torch_,
                              mode = "bilinear",
                              padding_mode = "border",
                              align_corners=True)[0,0,...]    






fixed_z = [93,318]


if args.no_padding:
    if RGB:
        data8 = np.zeros(img3D_warped.shape[1:],dtype=np.dtype([('R', 'u1'), ('G', 'u1'), ('B', 'u1')]))
        data8["R"] = (255*img3D_warped[0,...]).to(dtype=torch.uint8)
        data8["G"] = (255*img3D_warped[1,...]).to(dtype=torch.uint8)
        data8["B"] = (255*img3D_warped[2,...]).to(dtype=torch.uint8)
    else:
        data8 = (255*img3D_warped).numpy().astype(np.uint8)
        
    THE_AFFINE_ = 1.0 * THE_AFFINE
    THE_AFFINE_[1,-1] += THE_AFFINE[1,1] * fixed_z[0]
    THE_AFFINE_[0,0] /= scale
    THE_AFFINE_[2,2] /= scale

else:
    if RGB:
        data8 = np.zeros(THE_SHAPE,dtype=np.dtype([('R', 'u1'), ('G', 'u1'), ('B', 'u1')]))
        data8[:,fixed_z[0]:fixed_z[1],:]["R"] = (255*img3D_warped[0,...]).to(dtype=torch.uint8)
        data8[:,fixed_z[0]:fixed_z[1],:]["G"] = (255*img3D_warped[1,...]).to(dtype=torch.uint8)
        data8[:,fixed_z[0]:fixed_z[1],:]["B"] = (255*img3D_warped[2,...]).to(dtype=torch.uint8)
        
    else:
        img3D_warped_padded = torch.zeros(THE_SHAPE)
        img3D_warped_padded[:,fixed_z[0]:fixed_z[1],:] = img3D_warped
        data8 = (255*img3D_warped_padded).numpy().astype(np.uint8)

    THE_AFFINE_ = THE_AFFINE

new_image = nib.Nifti1Image(data8, affine=THE_AFFINE_)
new_image.header["cal_min"] = 100
new_image.header["cal_max"] = 255
nib.save(new_image,output_file)





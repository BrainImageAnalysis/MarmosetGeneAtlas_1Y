"""Map the registered sections of one compartment of the rerun to the BMCR template.

Same steps as registration/3D/map2BMCR.py, for the rerun: reads state 3 under the rerun root (SHIMO_RERUN_ROOT), not
the published data/. Paths can be set with SHIMO_INR / SHIMO_RERUN_ROOT / SHIMO_TEMPLATE. An existing output file is
never overwritten. The command-line arguments are those of map2BMCR.py; its header describes the sampling grid.

Input:  <SHIMO_RERUN_ROOT>/<mid>/out/<gene>/3/img/img_*.nii.gz for a gene compartment (10/img/ for a backlit
        compartment); with --RGB the imgR_, imgG_ and imgB_ files of the same folder.
        <SHIMO_INR>/<mid or mid_backlit>/<warp>: sampling grid of the INR stack alignment (torch file).
        SHIMO_TEMPLATE (new_ref_bl.nii): gives the shape and the affine of the output.
Output: --output_file, a NIfTI on the template grid; the section values are multiplied by 255 and stored as uint8
        (one R, G, B triplet per voxel with --RGB).
If the INR warp does not exist but the backlit of the marmoset has an ANTs composite transform to the template
(R08_0457), the sections are warped with that transform (ants_bl3d.py).

Usage (called by run_manualcorrs.sh):
  python map2BMCR_rerun.py --mid R08_0678 --gene 10_gene --RGB --mid_backlit same --output_file <folder>/img3D_BMCR.nii.gz
  --mid               marmoset ID
  --gene              compartment folder (e.g. 10_gene, 01_backlit)
  --mid_backlit       marmoset whose warp is used; "same" (default) = --mid
  --warp              warp file, relative to <SHIMO_INR>/<marmoset>/
  --RGB               map the R, G and B images and write an RGB volume
  --no_padding        write only the template y slices that the warp covers (93..317), sampled --no_padding_scale times
                      finer along x and z, instead of the full template grid
"""
import os, sys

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


# ---- command-line arguments
parser = argparse.ArgumentParser(description="")
parser.add_argument("--mid",type=str,required=True)
parser.add_argument("--mid_backlit",type=str,default="same")
parser.add_argument("--gene",type=str,required=True)
parser.add_argument("--output_file",type=str,required=True)
parser.add_argument("--warp",type=str,default="INR/stack/warp_g.tar.gz")
parser.add_argument("--RGB",action='store_true')
parser.add_argument("--no_padding",action='store_true')
parser.add_argument("--no_padding_scale",type=float,default=2.0)
args = parser.parse_args()

# ---- folders: INR warps (one folder per marmoset) and the rerun root
MNT = os.environ.get('SHIMO_MNT', os.path.expanduser('~/projects_mnt/'))   # folder that holds the data folders (ends with '/')
trafos = os.environ.get('SHIMO_INR', MNT + 'skibbe_database/ISH/')
data_db = os.environ.get('SHIMO_RERUN_ROOT', MNT + 'ISH_reg_pipeline_rerun_noslurm/')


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

# registered 2D sections: state 3 of a gene compartment, state 10 of a backlit compartment
moving_folder = data_db+"/"+MID+"/out/"+gene+"/"+("3/" if is_gene else "10/")+"img/" 

# ---- no INR warp but an ANTs backlit->template composite (R08_0457): warp with the composite (ants_bl3d.py), save, stop
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ants_bl3d
if not os.path.exists(trafo) and ants_bl3d.has_ants(TRAFO_MID) and not args.no_padding:
    ref_fn = os.environ.get('SHIMO_TEMPLATE', MNT + 'skibbe_database/template/STPT/new_ref_bl.nii')
    print("no INR warp; using ANTs composite", ants_bl3d.bl3d_dir(TRAFO_MID) + "trafo_01_Composite.h5")
    sections = sorted(glob.glob(moving_folder + "/img_*.nii.gz"))
    load = lambda f: nib.load(f).get_fdata(dtype=np.float32)
    if RGB:
        ch = {c: ants_bl3d.ants_to_template([load(s.replace("img_", "img" + c + "_")) for s in sections], TRAFO_MID, ref_fn)
              for c in "RGB"}
        data8 = np.zeros(ch["R"].shape, dtype=np.dtype([('R', 'u1'), ('G', 'u1'), ('B', 'u1')]))
        for c in "RGB":
            data8[c] = (255 * ch[c]).astype(np.uint8)
    else:
        data8 = (255 * ants_bl3d.ants_to_template([load(s) for s in sections], TRAFO_MID, ref_fn)).astype(np.uint8)
    new_image = nib.Nifti1Image(data8, affine=nib.load(ref_fn).affine)
    new_image.header["cal_min"] = 100
    new_image.header["cal_max"] = 255
    if os.path.exists(output_file):
        sys.exit('refusing to overwrite ' + output_file)
    nib.save(new_image, output_file)
    sys.exit(0)

# ---- INR warp: sampling grid for torch grid_sample (for each output voxel, the normalised coordinates in the stack)
warp_torch = torch.load(trafo)

# template: shape and affine of the output
ref_fn = os.environ.get('SHIMO_TEMPLATE', MNT + 'skibbe_database/template/STPT/new_ref_bl.nii')
THE_AFFINE = nib.load(ref_fn).affine
THE_SHAPE = nib.load(ref_fn).shape

# --no_padding: upsample the grid along x and z
if args.no_padding:
    scale = args.no_padding_scale
    warp_torch_ = torch.nn.functional.interpolate(warp_torch.permute([0,4,1,2,3]),scale_factor=[scale,1,scale],mode="trilinear").permute([0,2,3,4,1])
else:
    warp_torch_ = warp_torch


# ---- build the 3D stack (axis 1 = section axis; sections in reverse file order, each rot90(-1)) and sample it with
# the warp (bilinear). RGB: one stack per channel.
sections = glob.glob(moving_folder+"/img_*.nii.gz")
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


# ---- convert to uint8 and place on the output grid
# template y slices (axis 1) that the warp covers: 93..317
fixed_z = [93,318]


if args.no_padding:
    # output = the warped block only; the affine is shifted to y slice 93 and its x and z voxel sizes are divided by scale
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
    # output = full template grid, zero outside the y slices that the warp covers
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

# ---- save (cal_min and cal_max: display range stored in the header)
new_image = nib.Nifti1Image(data8, affine=THE_AFFINE_)
new_image.header["cal_min"] = 100
new_image.header["cal_max"] = 255
if os.path.exists(output_file):
    sys.exit('refusing to overwrite ' + output_file)
nib.save(new_image,output_file)

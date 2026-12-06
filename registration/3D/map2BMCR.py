"""Map the registered sections of one compartment (gene or backlit) of one marmoset to the BMCR template.

The sections are stacked in 3D and resampled with the sampling grid `warp_g.tar.gz` of the stack alignment with an
implicit neural representation (written by `registration/skibbe_INR_3D_stack_align/BMCR_align.py` for the backlit
stack of a marmoset). No registration is computed here.

Sibling scripts: `map2BMCR_4bl.py` (backlit sections only, one channel) and `map2BMCR_4segs.py` (segmentation maps).
This script is the one that reads the colour channels of the gene sections.

Command line (called by `run_map2BMCR.sh` and `run_map2BMCR_nobl.sh`):
    python map2BMCR.py --mid <marmoset> --gene <compartment> --output_file <file.nii.gz> [--RGB]
                       [--mid_backlit <marmoset>] [--warp <file>] [--no_padding] [--no_padding_scale <factor>]

    --mid               marmoset ID
    --gene              compartment name, e.g. 02_gene or 01_backlit. Names that contain "gene" are read from state 3
                        of the 2D registration, all other names from state 10 (backlit).
    --RGB               read the three colour channels of each section and write an RGB volume. Without it the
                        grey-value sections are mapped.
    --output_file       NIfTI file to write (its folder has to exist)
    --mid_backlit       marmoset whose sampling grid is used. Default "same": the marmoset given by --mid. Marmosets
                        without backlit images are mapped with the grid of another marmoset.
    --warp              path of the sampling grid below the folder of that marmoset (default INR/stack/warp_g.tar.gz)
    --no_padding        write only the part of the template that the grid covers, sampled `--no_padding_scale` times
                        finer in the plane of the sections. Without it the output has the shape of the template.
    --no_padding_scale  in-plane factor used with --no_padding (default 2.0)

Inputs
    <data_db>/<mid>/out/<gene>/3/img/img_*.nii.gz
                        registered sections of a gene compartment (`10/img/` for the backlit compartment), values
                        0 to 1. With --RGB the files `imgR_*`, `imgG_*` and `imgB_*` of the same folder are read.
    <trafos>/<mid or mid_backlit>/<warp>
                        sampling grid: tensor (1, X, Y, Z, 3) saved with torch.save. For each output voxel it holds the
                        position in the section stack in the normalised coordinates of `torch.nn.functional.grid_sample`
                        (-1 to 1). The coordinate along the section axis is rounded to a section, so the resampling
                        interpolates within a section and not between sections. The grid covers the slices
                        `fixed_z` (93 to 317) of the second template axis.
    <ref_fn>            BMCR template `new_ref_bl.nii`; its affine and shape define the output space.

Output
    <output_file>       8-bit NIfTI in template space (values 0 to 1 of the sections become 0 to 255). With
                        --no_padding the affine is the template affine with the origin moved to slice `fixed_z[0]` and
                        the voxel size of the first and third axis divided by `--no_padding_scale`.
                        With --RGB the volume has the data type (R, G, B).
"""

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


# Folders: set these to your own paths (each ends with '/').
# pipeline_root: folder of the registration pipeline. Used here: data/ (registered sections)
# align_db:      database of the stack alignment: ISH/<marmoset>/INR/stack/warp_g.tar.gz (sampling grids) and
#                template/STPT/new_ref_bl.nii (BMCR template)
pipeline_root = '/path/to/ISH_reg_pipeline/'
align_db = '/path/to/stack_alignment_database/'

# Command-line arguments (see the module docstring).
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

# Root folders: sampling grids of the stack alignment (one folder per marmoset) and registered sections.
trafos = align_db+'ISH/'
data_db = pipeline_root+'data/'


warp = args.warp
RGB = args.RGB
MID = args.mid
gene = args.gene
output_file = args.output_file
is_gene = "gene" in gene

MID_nora = MID+"_"+gene
# Marmoset whose sampling grid is used.
TRAFO_MID = MID if (args.mid_backlit == "same") else args.mid_backlit

print("MID : ",MID)
print("gene : ",gene,"  -> ",("gene" if is_gene else "backlit"))
print("MID_nora : ",MID_nora)
print("TRAFO_MID : ",TRAFO_MID)
print("RGB : ",RGB)
print("output file : ",output_file)
print("warp : ",warp)

trafo = trafos + TRAFO_MID + "/"+warp



# Registered sections: state 3 of the 2D registration for gene compartments, state 10 for the backlit compartment.
moving_folder = data_db+"/"+MID+"/out/"+gene+"/"+("3/" if is_gene else "10/")+"img/" 
# Sampling grid of the stack alignment: (1, X, Y, Z, 3), positions in the section stack for every output voxel.
warp_torch = torch.load(trafo)



# Template: its affine and shape define the output space.
ref_fn = align_db+"template/STPT/new_ref_bl.nii"
THE_AFFINE = nib.load(ref_fn).affine
THE_SHAPE = nib.load(ref_fn).shape

# --no_padding: interpolate the grid `scale` times finer along the first and third axis (the plane of the
# sections); the second axis (sections) keeps its size.
if args.no_padding:
    scale = args.no_padding_scale
    warp_torch_ = torch.nn.functional.interpolate(warp_torch.permute([0,4,1,2,3]),scale_factor=[scale,1,scale],mode="trilinear").permute([0,2,3,4,1])
else:
    warp_torch_ = warp_torch


# Section files, in reverse order of their file names.
sections = glob.glob(moving_folder+"/img_*.nii.gz")
sections.sort(reverse=True)


# Stack the sections and resample the stack on the grid (linear interpolation, border values outside the
# stack). Each section is rotated by 90 degrees.
if RGB:
    # Stack per colour channel: (3, shape_2D[1], number of sections, shape_2D[0]).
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
    # Grey-value stack: (shape_2D[1], number of sections, shape_2D[0]).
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






# Slices of the second template axis that the grid covers (the range used in BMCR_align.py).
fixed_z = [93,318]


# Convert to 8 bit and set the affine of the output.
if args.no_padding:
    if RGB:
        data8 = np.zeros(img3D_warped.shape[1:],dtype=np.dtype([('R', 'u1'), ('G', 'u1'), ('B', 'u1')]))
        data8["R"] = (255*img3D_warped[0,...]).to(dtype=torch.uint8)
        data8["G"] = (255*img3D_warped[1,...]).to(dtype=torch.uint8)
        data8["B"] = (255*img3D_warped[2,...]).to(dtype=torch.uint8)
    else:
        data8 = (255*img3D_warped).numpy().astype(np.uint8)
        
    # Template affine with the origin moved to slice fixed_z[0] of the second axis and the voxel size of the first
    # and third axis divided by `scale`.
    THE_AFFINE_ = 1.0 * THE_AFFINE
    THE_AFFINE_[1,-1] += THE_AFFINE[1,1] * fixed_z[0]
    THE_AFFINE_[0,0] /= scale
    THE_AFFINE_[2,2] /= scale

else:
    # Put the mapped slices into an empty volume of the template shape, at slices fixed_z[0] to fixed_z[1]-1.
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

# Save. cal_min and cal_max set the display range of the viewer.
new_image = nib.Nifti1Image(data8, affine=THE_AFFINE_)
new_image.header["cal_min"] = 100
new_image.header["cal_max"] = 255
nib.save(new_image,output_file)





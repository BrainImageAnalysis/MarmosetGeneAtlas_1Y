"""Backlit section to blockface section, state 0: rigid registration of one section with ANTsPy.

`align_bl` and `align_bl_tsure` in `ISH_2Dreg_slurm_state12_affineinit.ipynb` and
`ISH_2Dreg_slurm_state12_affineinit_nobf_slice.ipynb` submit
`call_regme_bl_avg1_antspy2.sh` as one SLURM job per section; it runs this script.

Command line:
    python regme_bl_avg1_antspy2.py --FNAME <name> --POSTTRAFO <prefix> --FIXED_N <fixed.nii.gz>
        --MOVE_N <moving.nii.gz> --OUT <out.nii.gz>

    --FNAME       file name of the section (printed only)
    --POSTTRAFO   prefix of the transform files to write; the composite transform is `<prefix>Composite.h5`
    --FIXED_N     fixed image: blockface section
    --MOVE_N      moving image: backlit section
    --OUT         registered backlit section to write

Both images are read with a pixel spacing of 1.
`ants.registration` and `ants.apply_transforms` are replaced by `myreg` (`registration/myregfun4.py`) and
`myapply` (`registration/myapply3.py`).
Transform type `ish_2d_bl_1`: rigid, Mattes mutual information, shrink factors 16, 8 and 4.
The registered section is written on the grid of the fixed image with linear interpolation; pixels that fall
outside the moving image get the value 1.
"""
import ants
import os
import sys
import numpy as np
import nibabel as nib
import argparse


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # registration/
from myregfun4 import myreg
ants.registration = myreg
from myapply3 import myapply
ants.apply_transforms = myapply



def run_reg(FNAME, POSTTRAFO, FIXED_N, MOVE_N, OUT):
    """Register MOVE_N to FIXED_N, write the transform with the prefix POSTTRAFO and the registered section to OUT."""
    # load images
    if True:
        move_ = nib.load(MOVE_N).get_fdata()
        fixed_ = nib.load(FIXED_N).get_fdata()
        move_inv = 1-move_
        MOVE_INV = ants.from_numpy(move_inv, spacing=(1, 1))
        MOVE = ants.from_numpy(move_, spacing=(1, 1))
        FIXED = ants.from_numpy(fixed_, spacing=(1., 1.))
    
     
    reg_cmp_2_bl_1 = ants.registration(fixed=FIXED, moving=MOVE, type_of_transform='ish_2d_bl_1',
                                             outprefix=POSTTRAFO)


    tx = reg_cmp_2_bl_1['fwdtransforms']
    warped1 = ants.apply_transforms(fixed=FIXED,
                                          moving=MOVE,
                                          transformlist=tx,
                                          interpolator='linear',
                                          defaultvalue=1,
                                          verbose=False)

    ants.image_write(warped1, OUT)



def main():
    """Read the command-line arguments and call `run_reg`."""
        
    parser = argparse.ArgumentParser(description='2d bl registration state 0')
    parser.add_argument('--FNAME', action='store', dest='FNAME')
    parser.add_argument('--POSTTRAFO', action='store', dest='POSTTRAFO')
    parser.add_argument('--FIXED_N', action='store', dest='FIXED_N')
    parser.add_argument('--MOVE_N', action='store', dest='MOVE_N')
    parser.add_argument('--OUT', action='store', dest='OUT')
    args = parser.parse_args()

    print('arguments:',args.FNAME, args.POSTTRAFO, args.FIXED_N, args.MOVE_N, args.OUT)
    
    run_reg(args.FNAME, args.POSTTRAFO, args.FIXED_N, args.MOVE_N, args.OUT)
    
    
if __name__ == '__main__':
    main()
    
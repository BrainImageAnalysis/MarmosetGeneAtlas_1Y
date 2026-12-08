"""Backlit section to blockface section, states 5 and higher: SyN registration of one section with ANTsPy.

`align_bl` and `align_bl_tsure` in `ISH_2Dreg_slurm_state12_affineinit.ipynb` and
`ISH_2Dreg_slurm_state12_affineinit_nobf_slice.ipynb` submit
`call_regme_bl_avg2_4_antspy2.sh` as one SLURM job per section; it runs this script.

Command line:
    python regme_bl_avg2_4_antspy2.py --PRETRAFO <start.h5> --POSTTRAFO <prefix> --BL0_N <nii> --BL2_N <nii>
        --FIXED_N <nii> --BLFIL_N <nii> --MOVE_N <nii> --OUT <out.nii.gz>

    --PRETRAFO    transform to start from: `Composite.h5` of this section from state 2
    --POSTTRAFO   prefix of the transform files to write; the composite transform is `<prefix>Composite.h5`
    --BL0_N       registered backlit section before this one, from the state before
    --BL2_N       registered backlit section after this one, from the state before
    --FIXED_N     blockface section
    --BLFIL_N     registered backlit section smoothed across sections (`filterd/` of the state before)
    --MOVE_N      moving image: backlit section (input NIfTI)
    --OUT         registered backlit section to write

All images are read with a pixel spacing of 1.
`ants.registration` and `ants.apply_transforms` are replaced by `myreg` (`registration/myregfun4.py`) and
`myapply` (`registration/myapply3.py`).
Before the registration, `ants.apply_transforms(..., compose=<prefix>_merged.nii.gz)` writes PRETRAFO as one
displacement field (`myapply` adds `.nii.gz` to the name given as `compose`). The registration takes
`<prefix>_merged.nii.gz` as its start transform.
Transform type `ish_2d_bl_2_4`: SyN (gradient step 0.05), shrink factors 4, 2 and 1. The moving image is compared
(Mattes mutual information) with three fixed images: BLFIL_N (weight 1), BL0_N (0.5) and BL2_N (0.5). FIXED_N is not
part of the metric.
The registered section is written on the grid of the fixed image with linear interpolation; pixels that fall
outside the moving image get the value 1.

`regme_bl_avg2_antspy2.py` (states 1 and 2, affine) and `regme_bl_avg2_3_antspy2.py` (states 3 and 4, SyN) take the
same arguments.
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

def run_reg(PRETRAFO, POSTTRAFO, BL0_N, BL2_N, FIXED_N, BLFIL_N, MOVE_N, OUT):
    """Register MOVE_N to FIXED_N, write the transform with the prefix POSTTRAFO and the registered section to OUT."""

    if True:
        MOVE = ants.from_numpy(nib.load(MOVE_N).get_fdata(), spacing=(1, 1))
        FIXED = ants.from_numpy(nib.load(FIXED_N).get_fdata(), spacing=(1., 1.))
        BL0 = ants.from_numpy(nib.load(BL0_N).get_fdata(), spacing=(1, 1))
        BL2 = ants.from_numpy(nib.load(BL2_N).get_fdata(), spacing=(1., 1.))
        BLFIL = ants.from_numpy(nib.load(BLFIL_N).get_fdata(), spacing=(1, 1))

    
    PRETRAFO_MERGED = POSTTRAFO+'_merged.nii.gz'
    print(f'PRETRAFO_MERGED:{PRETRAFO_MERGED}')
    
    warped1 = ants.apply_transforms(FIXED, MOVE, PRETRAFO, interpolator='linear', compose=PRETRAFO_MERGED)
    
    reg_bl_2_4 = ants.registration(fixed=FIXED, moving=MOVE, type_of_transform='ish_2d_bl_2_4',
                                         initial_transform=PRETRAFO_MERGED,
                                         BL0=BL0, BL2=BL2,BLFIL=BLFIL,
                                         outprefix=POSTTRAFO, 
                                         write_composite_transform=1, verbose=True)
    
    
    warped4 = ants.apply_transforms(fixed=FIXED,
                                  moving=MOVE,
                                  transformlist=reg_bl_2_4['fwdtransforms'],
                                  interpolator='linear',
                                  defaultvalue=1,
                                  verbose=True)

    ants.image_write(warped4, OUT)




def main():
    """Read the command-line arguments and call `run_reg`."""
        
    parser = argparse.ArgumentParser(description='2d ish to bl registration state >4')
    parser.add_argument('--PRETRAFO', action='store', dest='PRETRAFO')
    parser.add_argument('--POSTTRAFO', action='store', dest='POSTTRAFO')
    parser.add_argument('--BL0_N', action='store', dest='BL0_N')
    parser.add_argument('--BL2_N', action='store', dest='BL2_N')
    parser.add_argument('--FIXED_N', action='store', dest='FIXED_N')
    parser.add_argument('--BLFIL_N', action='store', dest='BLFIL_N')
    parser.add_argument('--MOVE_N', action='store', dest='MOVE_N')
    parser.add_argument('--OUT', action='store', dest='OUT')
    args = parser.parse_args()

    run_reg(args.PRETRAFO, args.POSTTRAFO, args.BL0_N, args.BL2_N, args.FIXED_N, args.BLFIL_N, args.MOVE_N, args.OUT)

    
if __name__ == '__main__':
    main()
    
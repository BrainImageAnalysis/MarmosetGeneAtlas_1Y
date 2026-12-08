"""Gene section to backlit section, state 1: affine registration of one section with ANTsPy.

`align_ish` (`ISH_2Dreg_slurm_state12_affineinit.ipynb` and
`ISH_2Dreg_slurm_state12_affineinit_nobf_slice.ipynb`) and `align_ish_tsure`
(`ISH_2Dreg_slurm_state12_affineinit_nobf_slice.ipynb`) submit
`call_regme_gene02_antspy2.sh` as one SLURM job per section; it runs this script.

Command line:
    python regme_gene02_antspy2.py --PRETRAFO <start.h5> --POSTTRAFO <prefix> --BL0_N <nii> --BL2_N <nii>
        --FIXED_N <nii> --CMPFIL_N <nii> --MOVE_N <nii> --OUT <out.nii.gz>

    --PRETRAFO    transform to start from: `Composite.h5` of this section from the state before
    --POSTTRAFO   prefix of the transform files to write; the composite transform is `<prefix>Composite.h5`
    --BL0_N       registered gene section before this one, from the state before
    --BL2_N       registered gene section after this one, from the state before
    --FIXED_N     fixed image: registered backlit section smoothed across sections (`out/01_backlit/10/filterd/`)
    --CMPFIL_N    registered gene section smoothed across sections (`filterd/` of the state before)
    --MOVE_N      moving image: gene section (input NIfTI)
    --OUT         registered gene section to write

All images are read with a pixel spacing of 1.
`ants.registration` and `ants.apply_transforms` are replaced by `myreg` (`registration/myregfun4.py`) and
`myapply` (`registration/myapply3.py`).
Transform type `ish_state1`: affine, shrink factors 16, 8, 4 and 2. The registration runs on the inverted images
(1 - value) of MOVE_N and FIXED_N: the inverted moving image is compared (Mattes mutual information) with four fixed
images: the inverted FIXED_N (weight 1), CMPFIL_N (1), BL0_N (0.5) and BL2_N (0.5). The transform is then applied to
MOVE_N itself.
The registered section is written on the grid of the fixed image with linear interpolation; pixels that fall
outside the moving image get the value 1.

`regme_gene03_antspy2.py` (state 2, SyN) and `regme_gene03_antspy2_slice.py` (state 2 for chosen sections) take the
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


def run_reg(PRETRAFO, POSTTRAFO, BL0_N, BL2_N, FIXED_N, CMPFIL_N, MOVE_N, OUT):
    """Register MOVE_N to FIXED_N, write the transform with the prefix POSTTRAFO and the registered section to OUT."""

    if True:
        move_ = nib.load(MOVE_N).get_fdata()
        fixed_ = nib.load(FIXED_N).get_fdata()
        
        MOVE = ants.from_numpy(move_, spacing=(1, 1))
        FIXED = ants.from_numpy(fixed_, spacing=(1., 1.))
        BL0 = ants.from_numpy(nib.load(BL0_N).get_fdata(), spacing=(1, 1))
        BL2 = ants.from_numpy(nib.load(BL2_N).get_fdata(), spacing=(1., 1.))
        CMPFIL = ants.from_numpy(nib.load(CMPFIL_N).get_fdata(), spacing=(1, 1))
    
        move_t = 1-move_
        fixed_t = 1-fixed_
        MOVE_T = ants.from_numpy(move_t, spacing=(1, 1))
        FIXED_T = ants.from_numpy(fixed_t, spacing=(1., 1.))
    

    if True:
        reg_cmp_2_bl_2 = ants.registration(fixed=FIXED_T, moving=MOVE_T, type_of_transform='ish_state1',
                                         initial_transform = PRETRAFO,
                                         BL0=BL0, BL2=BL2,CMPFIL=CMPFIL,
                                         outprefix=POSTTRAFO, 
                                         write_composite_transform=1, verbose=True)
    
    print('reg_cmp_2_bl_2', 'done')
    

    warped2 = ants.apply_transforms(fixed=FIXED,
                                  moving=MOVE,
                                  transformlist=reg_cmp_2_bl_2['fwdtransforms'],
                                  interpolator='linear',
                                  defaultvalue=1,
                                  verbose=False)

    ants.image_write(warped2, OUT)

    print('saved:',OUT)
    




def main():
    """Read the command-line arguments and call `run_reg`."""
    parser = argparse.ArgumentParser(description='2d ish to bl registration state 1')
    parser.add_argument('--PRETRAFO', action='store', dest='PRETRAFO')
    parser.add_argument('--POSTTRAFO', action='store', dest='POSTTRAFO')
    parser.add_argument('--BL0_N', action='store', dest='BL0_N')
    parser.add_argument('--BL2_N', action='store', dest='BL2_N')
    parser.add_argument('--FIXED_N', action='store', dest='FIXED_N')
    parser.add_argument('--CMPFIL_N', action='store', dest='CMPFIL_N')
    parser.add_argument('--MOVE_N', action='store', dest='MOVE_N')
    parser.add_argument('--OUT', action='store', dest='OUT')
    args = parser.parse_args()

    run_reg(args.PRETRAFO, args.POSTTRAFO, args.BL0_N, args.BL2_N, args.FIXED_N, args.CMPFIL_N, args.MOVE_N, args.OUT)

if __name__ == '__main__':
    main()
    
"""Gene section to backlit section, state 0: rigid registration of one section with ANTsPy.

`align_ish` (`ISH_2Dreg_slurm_state12_affineinit.ipynb` and
`ISH_2Dreg_slurm_state12_affineinit_nobf_slice.ipynb`) and `align_ish_tsure`
(`ISH_2Dreg_slurm_state12_affineinit_nobf_slice.ipynb`) submit
`call_regme_gene01_antspy2.sh` as one SLURM job per section; it runs this script.

Command line:
    python regme_gene01_affineinit_antspy2.py --POSTTRAFO <prefix> --OUT <out.nii.gz>
        --fixed_n <fixed.nii.gz> --move_n <moving.nii.gz>

    --POSTTRAFO   prefix of the transform files to write; the composite transform is `<prefix>Composite.h5`
    --OUT         registered gene section to write
    --fixed_n     fixed image: registered backlit section smoothed across sections (`out/01_backlit/10/filterd/`)
    --move_n      moving image: gene section

Both images are read with a pixel spacing of 1.
`ants.registration` and `ants.apply_transforms` are replaced by `myreg` (`registration/myregfun4.py`) and
`myapply` (`registration/myapply3.py`).
`ants.affine_initializer` gives the start transform; it is written to `<prefix>.txt`, with `trafo_` in the prefix
replaced by `trafo_affineinit_`.
Transform type `ish_affineinit_state0`: rigid, Mattes mutual information, shrink factors 16, 8 and 4.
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



def run_reg(POSTTRAFO, OUT, fixed_n, move_n):
    """Register move_n to fixed_n, write the transform with the prefix POSTTRAFO and the registered section to OUT."""
    
    print('move_n:{}, fixed_n:{}'.format(move_n,fixed_n))
    # load images

    if True:
        move_ = nib.load(move_n).get_fdata()
        fixed_ = nib.load(fixed_n).get_fdata()
        
        MOVE = ants.from_numpy(move_, spacing=(1, 1))
        FIXED = ants.from_numpy(fixed_, spacing=(1., 1.))

        
    affineinit = ants.affine_initializer(FIXED, MOVE, txfn=POSTTRAFO.replace('trafo_','trafo_affineinit_')+'.txt')        
    reg_cmp_2_bl_1 = ants.registration(fixed=FIXED, moving=MOVE, type_of_transform='ish_affineinit_state0',
                                       initial_transform = affineinit, outprefix=POSTTRAFO)


    tx = reg_cmp_2_bl_1['fwdtransforms']
    warped1 = ants.apply_transforms(fixed=FIXED,
                                          moving=MOVE,
                                          transformlist=reg_cmp_2_bl_1['fwdtransforms'],
                                          interpolator='linear',
                                          defaultvalue=1,
                                          verbose=False)

    ants.image_write(warped1, OUT)
    



def main():
    """Read the command-line arguments and call `run_reg`."""
    parser = argparse.ArgumentParser(description='2d ish to bl registration state 0 with affine initializer')
    parser.add_argument('--POSTTRAFO', action='store', dest='POSTTRAFO')
    parser.add_argument('--OUT', action='store', dest='OUT')
    parser.add_argument('--fixed_n', action='store', dest='fixed_n')
    parser.add_argument('--move_n', action='store', dest='move_n')
    args = parser.parse_args()

    print('arguments:',args.POSTTRAFO, args.OUT, args.fixed_n, args.move_n)
    
    run_reg(args.POSTTRAFO, args.OUT, args.fixed_n, args.move_n)
    

if __name__ == '__main__':
    main()
    
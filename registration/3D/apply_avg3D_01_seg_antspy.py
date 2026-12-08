"""Apply the backlit-to-template transform of a marmoset to a segmentation stack.

`align_interpolated_seg_stacks_2_bmcr` and `align_interpolated_seg_stacks_2_bmcr_tsure` in
`ISH_3D_recon_adult-3D.ipynb` submit `call_apply_avg3D_01_seg_antspy.sh`, which runs this script.

Command line:
    python apply_avg3D_01_seg_antspy.py --POSTTRAFO <prefix> --REF_N <reference.nii> --MOVE_N <stack.nii.gz> --OUT <out.nii.gz>

    --POSTTRAFO   prefix of the transform written by `regme_avg3D_01_antspy.py`; the file `<prefix>Composite.h5` is applied
    --REF_N       reference volume that defines the output grid
    --MOVE_N      segmentation stack that is transformed
    --OUT         file to write

The voxel sizes and origins of both volumes are taken from their NIfTI affines (see `run_reg`). The transform is
applied with `myapply` of `registration/myapply3.py` and the `multiLabel` interpolator.
"""
import ants
import os
import sys
import numpy as np
import nibabel as nib
import argparse


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # registration/
# `ants.apply_transforms` is replaced by `myapply` of registration/myapply3.py.
from myapply3 import myapply
ants.apply_transforms = myapply


def run_reg(POSTTRAFO, REF_N, MOVE_N, OUT):
    """Transform the stack MOVE_N onto the grid of REF_N with `<POSTTRAFO>Composite.h5` and write it to OUT."""

    print('in run_reg')

    # Voxel sizes (diagonal of the affine) and origins (last column) of both volumes. The second array axis is
    # named z and the third y. The first two origin components of the reference change sign; those of the stack
    # are used as stored.
    ref_nib = nib.load(REF_N)
    ref_transx = -(ref_nib.affine[0,3])
    ref_transz = -ref_nib.affine[1,3]
    ref_transy = ref_nib.affine[2,3]
    ref_spacex = ref_nib.affine[0,0]
    ref_spacez = ref_nib.affine[1,1]
    ref_spacey = ref_nib.affine[2,2]

    move_nib = nib.load(MOVE_N)
    move_transx = move_nib.affine[0,3]
    move_transz = move_nib.affine[1,3]
    move_transy = move_nib.affine[2,3]
    move_spacex = move_nib.affine[0,0]
    move_spacez = move_nib.affine[1,1]
    move_spacey = move_nib.affine[2,2]

    print(f'ref:  x:{ref_spacex},   y:{ref_spacey}, z:{ref_spacez}')
    print(f'move: x:{move_spacex},    y:{move_spacey},  z:{move_spacez}')

    # ANTs images with these voxel sizes and origins and the direction matrix diag(-1, -1, 1).
    if True:
        REF = ants.from_numpy(nib.load(REF_N).get_fdata(), spacing=(ref_spacex,ref_spacez,ref_spacey), origin=(ref_transx,ref_transz,ref_transy), direction=[[-1., 0., 0.], [0., -1., 0.], [0., 0., 1.]])
        MOVE = ants.from_numpy(nib.load(MOVE_N).get_fdata(), spacing=(move_spacex,move_spacez,move_spacey), origin=(move_transx,move_transz,move_transy), direction=[[-1., 0., 0.], [0., -1., 0.], [0., 0., 1.]])


    warped = ants.apply_transforms(fixed=REF,
                                  moving=MOVE,
                                  transformlist=POSTTRAFO+'Composite.h5',
                                  interpolator='multiLabel',
                                  defaultvalue=1,
                                  verbose=True,
                                  threedflag=False)


    ants.image_write(warped, OUT)


def main():
    """Read the command-line arguments and call `run_reg`."""

    print('main of apply_avg3D_01_seg_antspy.py')

    parser = argparse.ArgumentParser(description='2d ish to bl registration state 2')
    parser.add_argument('--POSTTRAFO', action='store', dest='POSTTRAFO')
    parser.add_argument('--REF_N', action='store', dest='REF_N')
    parser.add_argument('--MOVE_N', action='store', dest='MOVE_N')
    parser.add_argument('--OUT', action='store', dest='OUT')
    args = parser.parse_args()

    run_reg(args.POSTTRAFO, args.REF_N, args.MOVE_N, args.OUT)


if __name__ == '__main__':
    main()

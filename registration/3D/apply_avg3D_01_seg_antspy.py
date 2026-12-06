"""Apply the backlit-to-template transform to a segmentation stack, using the voxel sizes and origins of the NIfTI headers."""
import ants
import os
import sys
import numpy as np
import nibabel as nib
import argparse


sys.path.insert(0, '/home/username/shimogori/shimogori_adult/registration/')
from myapply3 import myapply
ants.apply_transforms = myapply


def run_reg(POSTTRAFO, REF_N, MOVE_N, OUT):

    print('in run_reg')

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

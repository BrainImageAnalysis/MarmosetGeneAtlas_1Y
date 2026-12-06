"""Register a 3D backlit stack to the template with ANTs and save the transform and the warped stack."""
import ants
import os
import sys
import numpy as np
import nibabel as nib
import argparse


sys.path.insert(0, '/home/username/shimogori/shimogori_adult/registration/')
from myregfun3 import myreg
ants.registration = myreg


def run_reg(POSTTRAFO, REF_N, MOVE_N, OUT):

    MOVE = ants.iMath(ants.from_numpy(nib.load(MOVE_N).get_fdata(), spacing=(1, 1, 1)), 'Normalize')
    REF = ants.iMath(ants.from_numpy(nib.load(REF_N).get_fdata(), spacing=(1., 1., 1.)), 'Normalize')

    reg_3d_cmp_avg3D = ants.registration(fixed=REF, moving=MOVE, type_of_transform='ish_3d_apply3D',
                                         outprefix=POSTTRAFO,
                                         write_composite_transform=1, verbose=True)

    print('reg_3d_cmp_avg3D', 'done')


    warped = ants.apply_transforms(fixed=REF,
                                  moving=MOVE,
                                  transformlist=reg_3d_cmp_avg3D['fwdtransforms'],
                                  interpolator='linear',
                                  defaultvalue=1,
                                  verbose=True)


    ants.image_write(warped, OUT)


def main():

    parser = argparse.ArgumentParser(description='align bl to bmca template')
    parser.add_argument('--MOVE_N', action='store', dest='MOVE_N')
    parser.add_argument('--REF_N', action='store', dest='REF_N')
    parser.add_argument('--OUT', action='store', dest='OUT')
    parser.add_argument('--POSTTRAFO', action='store', dest='POSTTRAFO')

    args = parser.parse_args()

    run_reg(args.POSTTRAFO, args.REF_N, args.MOVE_N, args.OUT)


if __name__ == '__main__':
    main()

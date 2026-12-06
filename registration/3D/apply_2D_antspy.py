"""Apply a 2D registration transform to one image (linear interpolation)."""
import ants
import os
import sys
import numpy as np
import nibabel as nib
import argparse


sys.path.insert(0, '/home/username/shimogori/shimogori_adult/registration/')
from myregfun3 import myreg
ants.registration = myreg


def run_reg(POSTTRAFO, FIXED_N, MOVE_N, OUT):

    MOVE = ants.iMath(ants.from_numpy(nib.load(MOVE_N).get_fdata(), spacing=(1, 1)), 'Normalize')
    FIXED = ants.iMath(ants.from_numpy(nib.load(FIXED_N).get_fdata(), spacing=(1., 1.)), 'Normalize')


    warped = ants.apply_transforms(fixed=FIXED,
                                  moving=MOVE,
                                  transformlist=POSTTRAFO,
                                  interpolator='linear',
                                  defaultvalue=1,
                                  verbose=True)

    ants.image_write(warped, OUT)


def main():

    parser = argparse.ArgumentParser(description='2d ish to bl registration state 2')
    parser.add_argument('--POSTTRAFO', action='store', dest='POSTTRAFO')
    parser.add_argument('--FIXED_N', action='store', dest='FIXED_N')
    parser.add_argument('--MOVE_N', action='store', dest='MOVE_N')
    parser.add_argument('--OUT', action='store', dest='OUT')
    args = parser.parse_args()

    run_reg(args.POSTTRAFO, args.FIXED_N, args.MOVE_N, args.OUT)


if __name__ == '__main__':
    main()

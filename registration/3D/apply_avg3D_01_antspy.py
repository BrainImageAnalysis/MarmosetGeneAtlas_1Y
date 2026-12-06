"""Apply a 3D transform to an image stack (linear interpolation)."""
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

    MOVE = ants.iMath(ants.from_numpy(nib.load(MOVE_N).get_fdata(), spacing=(1, 1, 3)), 'Normalize')
    REF = ants.iMath(ants.from_numpy(nib.load(REF_N).get_fdata(), spacing=(1., 1., 1.)), 'Normalize')

    tx = ants.read_transform(POSTTRAFO)
    warped = tx.apply_to_image(MOVE, REF, interpolation='linear')


    ants.image_write(warped, OUT)


def main():

    parser = argparse.ArgumentParser(description='2d ish to bl registration state 2')
    parser.add_argument('--POSTTRAFO', action='store', dest='POSTTRAFO')
    parser.add_argument('--REF_N', action='store', dest='REF_N')
    parser.add_argument('--MOVE_N', action='store', dest='MOVE_N')
    parser.add_argument('--OUT', action='store', dest='OUT')
    args = parser.parse_args()

    run_reg(args.POSTTRAFO, args.REF_N, args.MOVE_N, args.OUT)


if __name__ == '__main__':
    main()

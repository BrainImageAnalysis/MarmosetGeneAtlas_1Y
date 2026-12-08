"""Apply the transform of the 2D registration of one section to another image of that section.

`align_save_gene_rgbs` in `ISH_3D_recon_adult-3D.ipynb` uses it to bring the R, G and B images of a gene section onto
the registered grey-value image of that section. It submits `call_apply_2D_antspy.sh`, which runs this script.

Command line:
    python apply_2D_antspy.py --POSTTRAFO <prefix> --FIXED_N <target.nii.gz> --MOVE_N <moving.nii.gz> --OUT <out.nii.gz>

    --POSTTRAFO   prefix of the transform of the 2D registration (`.../trafo/trafo_img_<n>`); the file
                  `<prefix>Composite.h5` is applied with `ants.apply_transforms`
    --FIXED_N     2D image that defines the output grid
    --MOVE_N      2D image that is transformed
    --OUT         file to write

Both images are read with a pixel spacing of 1 and scaled to the range 0 to 1 (`iMath Normalize`). The interpolation
is linear; pixels that fall outside the moving image get the value 1.
"""
import ants
import os
import sys
import numpy as np
import nibabel as nib
import argparse


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # registration/
from myregfun3 import myreg
ants.registration = myreg


def run_reg(POSTTRAFO, FIXED_N, MOVE_N, OUT):
    """Transform the image MOVE_N onto the grid of FIXED_N with `<POSTTRAFO>Composite.h5` and write it to OUT."""

    MOVE = ants.iMath(ants.from_numpy(nib.load(MOVE_N).get_fdata(), spacing=(1, 1)), 'Normalize')
    FIXED = ants.iMath(ants.from_numpy(nib.load(FIXED_N).get_fdata(), spacing=(1., 1.)), 'Normalize')


    warped = ants.apply_transforms(fixed=FIXED,
                                  moving=MOVE,
                                  transformlist=POSTTRAFO+'Composite.h5',
                                  interpolator='linear',
                                  defaultvalue=1,
                                  verbose=True)

    ants.image_write(warped, OUT)


def main():
    """Read the command-line arguments and call `run_reg`."""

    parser = argparse.ArgumentParser(description='2d ish to bl registration state 2')
    parser.add_argument('--POSTTRAFO', action='store', dest='POSTTRAFO')
    parser.add_argument('--FIXED_N', action='store', dest='FIXED_N')
    parser.add_argument('--MOVE_N', action='store', dest='MOVE_N')
    parser.add_argument('--OUT', action='store', dest='OUT')
    args = parser.parse_args()

    run_reg(args.POSTTRAFO, args.FIXED_N, args.MOVE_N, args.OUT)


if __name__ == '__main__':
    main()

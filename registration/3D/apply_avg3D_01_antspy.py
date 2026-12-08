"""Apply a 3D transform to a section stack and resample it on the grid of a reference volume.

`align_gene_2_bmcabl` and `align_gene_2_bmcabl_tsure` in `ISH_3D_recon_adult-3D.ipynb` use it for the stacks `img`,
`imgR`, `imgG` and `imgB` of each gene compartment. They submit `call_apply_avg3D_01_antspy.sh`, which runs this
script.

Command line:
    python apply_avg3D_01_antspy.py --POSTTRAFO <prefix> --REF_N <reference.nii> --MOVE_N <stack.nii.gz> --OUT <out.nii.gz>

    --POSTTRAFO   prefix of the transform written by `regme_avg3D_01_antspy.py`; the file `<prefix>Composite.h5` is
                  applied with `ants.apply_transforms`
    --REF_N       reference volume that defines the output grid
    --MOVE_N      stack that is transformed
    --OUT         file to write

The stack is read with a voxel spacing of (1, 1, 3) and the reference with (1, 1, 1); both are scaled to the range
0 to 1 (`iMath Normalize`). The interpolation is linear.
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


def run_reg(POSTTRAFO, REF_N, MOVE_N, OUT):
    """Transform the stack MOVE_N onto the grid of REF_N with `<POSTTRAFO>Composite.h5` and write it to OUT."""

    MOVE = ants.iMath(ants.from_numpy(nib.load(MOVE_N).get_fdata(), spacing=(1, 1, 3)), 'Normalize')
    REF = ants.iMath(ants.from_numpy(nib.load(REF_N).get_fdata(), spacing=(1., 1., 1.)), 'Normalize')

    warped = ants.apply_transforms(fixed=REF, moving=MOVE, transformlist=[POSTTRAFO+'Composite.h5'],
                                   interpolator='linear', defaultvalue=0)


    ants.image_write(warped, OUT)


def main():
    """Read the command-line arguments and call `run_reg`."""

    parser = argparse.ArgumentParser(description='2d ish to bl registration state 2')
    parser.add_argument('--POSTTRAFO', action='store', dest='POSTTRAFO')
    parser.add_argument('--REF_N', action='store', dest='REF_N')
    parser.add_argument('--MOVE_N', action='store', dest='MOVE_N')
    parser.add_argument('--OUT', action='store', dest='OUT')
    args = parser.parse_args()

    run_reg(args.POSTTRAFO, args.REF_N, args.MOVE_N, args.OUT)


if __name__ == '__main__':
    main()

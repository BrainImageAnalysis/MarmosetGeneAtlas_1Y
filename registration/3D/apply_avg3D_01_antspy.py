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

Both volumes are placed in physical space with the voxel sizes and origins of their NIfTI affines and the direction
matrix diag(-1, -1, 1) (`load_with_geometry`); their values are not rescaled. The transform is applied with
`myapply` of `registration/myapply3.py`: linear interpolation; voxels that fall outside the stack get the value 1.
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


def load_with_geometry(path, reference):
    """Read a NIfTI volume as an ANTs image in physical space.

    The voxel sizes are the diagonal of the NIfTI affine and the origin is its last column; the direction matrix is
    diag(-1, -1, 1). For the template (`reference=True`) the first two origin components change sign; those of a
    section stack are used as stored.
    """
    nii = nib.load(path)
    affine = nii.affine
    sign = -1 if reference else 1
    origin = (sign * affine[0, 3], sign * affine[1, 3], affine[2, 3])
    spacing = (affine[0, 0], affine[1, 1], affine[2, 2])
    return ants.from_numpy(nii.get_fdata(), spacing=spacing, origin=origin,
                           direction=[[-1., 0., 0.], [0., -1., 0.], [0., 0., 1.]])


def run_reg(POSTTRAFO, REF_N, MOVE_N, OUT):
    """Transform the stack MOVE_N onto the grid of REF_N with `<POSTTRAFO>Composite.h5` and write it to OUT."""

    MOVE = load_with_geometry(MOVE_N, reference=False)
    REF = load_with_geometry(REF_N, reference=True)

    warped = ants.apply_transforms(fixed=REF, moving=MOVE, transformlist=POSTTRAFO+'Composite.h5',
                                   interpolator='linear', defaultvalue=1)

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

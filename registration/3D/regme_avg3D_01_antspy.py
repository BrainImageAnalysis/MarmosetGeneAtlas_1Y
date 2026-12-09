"""Register the 3D backlit stack of a marmoset to the template with ANTs.

`align_bl_2_bmcabl` in `ISH_3D_recon_adult-3D.ipynb` submits `call_regme_avg3D_01_antspy.sh`, which runs this script.

Command line:
    python regme_avg3D_01_antspy.py --MOVE_N <stack.nii.gz> --REF_N <reference.nii> --OUT <out.nii.gz> --POSTTRAFO <prefix>

    --MOVE_N      backlit stack (moving image)
    --REF_N       template volume (registration target)
    --OUT         warped backlit stack to write
    --POSTTRAFO   prefix of the transform files to write; the composite transform is `<prefix>Composite.h5`

Both volumes are placed in physical space with the voxel sizes and origins of their NIfTI affines and the direction
matrix diag(-1, -1, 1) (`load_with_geometry`); their values are not rescaled. The registration runs with `myreg` of
`registration/myregfun3.py` (transform type `ish_avg_01_backlit`). The warped stack is resampled with linear
interpolation; voxels that fall outside the moving stack get the value 1.
"""
import ants
import os
import sys
import numpy as np
import nibabel as nib
import argparse


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # registration/
# `ants.registration` is replaced by `myreg` of registration/myregfun3.py.
from myregfun3 import myreg
ants.registration = myreg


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
    """Register MOVE_N to REF_N, write the transform with the prefix POSTTRAFO and the warped stack to OUT."""

    MOVE = load_with_geometry(MOVE_N, reference=False)
    REF = load_with_geometry(REF_N, reference=True)

    reg_3d_cmp_avg3D = ants.registration(fixed=REF, moving=MOVE, type_of_transform='ish_avg_01_backlit',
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
    """Read the command-line arguments and call `run_reg`."""

    parser = argparse.ArgumentParser(description='align bl to bmca template')
    parser.add_argument('--MOVE_N', action='store', dest='MOVE_N')
    parser.add_argument('--REF_N', action='store', dest='REF_N')
    parser.add_argument('--OUT', action='store', dest='OUT')
    parser.add_argument('--POSTTRAFO', action='store', dest='POSTTRAFO')

    args = parser.parse_args()

    run_reg(args.POSTTRAFO, args.REF_N, args.MOVE_N, args.OUT)


if __name__ == '__main__':
    main()

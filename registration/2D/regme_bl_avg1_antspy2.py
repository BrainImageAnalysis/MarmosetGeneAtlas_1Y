import ants
import os
import sys
import numpy as np
import nibabel as nib
import argparse


sys.path.insert(0, '/home/username/shimogori/shimogori_adult/registration/')
from myregfun4 import myreg
ants.registration = myreg
from myapply3 import myapply
ants.apply_transforms = myapply



def run_reg(FNAME, POSTTRAFO, FIXED_N, MOVE_N, OUT):
    # load images
    if True:
        move_ = nib.load(MOVE_N).get_fdata()
        fixed_ = nib.load(FIXED_N).get_fdata()
        move_inv = 1-move_
        MOVE_INV = ants.from_numpy(move_inv, spacing=(1, 1))
        MOVE = ants.from_numpy(move_, spacing=(1, 1))
        FIXED = ants.from_numpy(fixed_, spacing=(1., 1.))
    
     
    reg_cmp_2_bl_1 = ants.registration(fixed=FIXED, moving=MOVE, type_of_transform='ish_2d_bl_1',
                                             outprefix=POSTTRAFO)


    tx = reg_cmp_2_bl_1['fwdtransforms']
    warped1 = ants.apply_transforms(fixed=FIXED,
                                          moving=MOVE,
                                          transformlist=tx,
                                          interpolator='linear',
                                          defaultvalue=1,
                                          verbose=False)

    ants.image_write(warped1, OUT)



def main():
        
    parser = argparse.ArgumentParser(description='2d bl registration state 0')
    parser.add_argument('--FNAME', action='store', dest='FNAME')
    parser.add_argument('--POSTTRAFO', action='store', dest='POSTTRAFO')
    parser.add_argument('--FIXED_N', action='store', dest='FIXED_N')
    parser.add_argument('--MOVE_N', action='store', dest='MOVE_N')
    parser.add_argument('--OUT', action='store', dest='OUT')
    args = parser.parse_args()

    print('arguments:',args.FNAME, args.POSTTRAFO, args.FIXED_N, args.MOVE_N, args.OUT)
    
    run_reg(args.FNAME, args.POSTTRAFO, args.FIXED_N, args.MOVE_N, args.OUT)
    
    
if __name__ == '__main__':
    main()
    
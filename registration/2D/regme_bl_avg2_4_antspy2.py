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

def run_reg(PRETRAFO, POSTTRAFO, BL0_N, BL2_N, FIXED_N, BLFIL_N, MOVE_N, OUT):

    if False:
        MOVE = ants.image_read(MOVE_N)
        FIXED = ants.image_read(FIXED_N)
        BL0 = ants.image_read(BL0_N)
        BL2 = ants.image_read(BL2_N)
        BLFIL = ants.image_read(BLFIL_N)

    
    if True:
        MOVE = ants.from_numpy(nib.load(MOVE_N).get_fdata(), spacing=(1, 1))
        FIXED = ants.from_numpy(nib.load(FIXED_N).get_fdata(), spacing=(1., 1.))
        BL0 = ants.from_numpy(nib.load(BL0_N).get_fdata(), spacing=(1, 1))
        BL2 = ants.from_numpy(nib.load(BL2_N).get_fdata(), spacing=(1., 1.))
        BLFIL = ants.from_numpy(nib.load(BLFIL_N).get_fdata(), spacing=(1, 1))

    
    if False:
        MOVE = ants.iMath(ants.from_numpy(nib.load(MOVE_N).get_fdata(), spacing=(1, 1)), 'Normalize')
        FIXED = ants.iMath(ants.from_numpy(nib.load(FIXED_N).get_fdata(), spacing=(1., 1.)), 'Normalize')
        BL0 = ants.iMath(ants.from_numpy(nib.load(BL0_N).get_fdata(), spacing=(1, 1)), 'Normalize')
        BL2 = ants.iMath(ants.from_numpy(nib.load(BL2_N).get_fdata(), spacing=(1., 1.)), 'Normalize')
        BLFIL = ants.iMath(ants.from_numpy(nib.load(BLFIL_N).get_fdata(), spacing=(1, 1)), 'Normalize')
    
    PRETRAFO_MERGED = POSTTRAFO+'_merged.nii.gz'#odir_trafo+'/trafo_'+FNAME.replace('.nii.gz','_merged')
    print(f'PRETRAFO_MERGED:{PRETRAFO_MERGED}')
    
    warped1 = ants.apply_transforms(FIXED, MOVE, PRETRAFO, interpolator='linear', compose=PRETRAFO_MERGED)
    
    reg_bl_2_4 = ants.registration(fixed=FIXED, moving=MOVE, type_of_transform='ish_2d_bl_2_4',
                                         initial_transform=PRETRAFO_MERGED,
                                         BL0=BL0, BL2=BL2,BLFIL=BLFIL,
                                         outprefix=POSTTRAFO, 
                                         write_composite_transform=1, verbose=True)
    
    #print('reg_bl_2_4', 'done')
    
    
    warped4 = ants.apply_transforms(fixed=FIXED,
                                  moving=MOVE,
                                  transformlist=reg_bl_2_4['fwdtransforms'],
                                  interpolator='linear',
                                  defaultvalue=1,
                                  verbose=True)

    #bl_ants.plot(overlay=warped4, overlay_alpha=0.3)

    ants.image_write(warped4, OUT)




def main():
        
    parser = argparse.ArgumentParser(description='2d ish to bl registration state >4')
    parser.add_argument('--PRETRAFO', action='store', dest='PRETRAFO')
    parser.add_argument('--POSTTRAFO', action='store', dest='POSTTRAFO')
    parser.add_argument('--BL0_N', action='store', dest='BL0_N')
    parser.add_argument('--BL2_N', action='store', dest='BL2_N')
    parser.add_argument('--FIXED_N', action='store', dest='FIXED_N')
    parser.add_argument('--BLFIL_N', action='store', dest='BLFIL_N')
    parser.add_argument('--MOVE_N', action='store', dest='MOVE_N')
    parser.add_argument('--OUT', action='store', dest='OUT')
    args = parser.parse_args()

    run_reg(args.PRETRAFO, args.POSTTRAFO, args.BL0_N, args.BL2_N, args.FIXED_N, args.BLFIL_N, args.MOVE_N, args.OUT)

    
if __name__ == '__main__':
    main()
    
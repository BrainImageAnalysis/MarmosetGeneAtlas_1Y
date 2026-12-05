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



def run_reg(PRETRAFO, POSTTRAFO, BL0_N, BL2_N, FIXED_N, CMPFIL_N, MOVE_N, OUT):

    if False:
        MOVE = ants.image_read(MOVE_N)
        FIXED = ants.image_read(FIXED_N)
        BL0 = ants.image_read(BL0_N)
        BL2 = ants.image_read(BL2_N)
        CMPFIL = ants.image_read(CMPFIL_N)
        
    
    if True:
        move_ = nib.load(MOVE_N).get_fdata()
        fixed_ = nib.load(FIXED_N).get_fdata()
        
        MOVE = ants.from_numpy(move_, spacing=(1, 1))
        FIXED = ants.from_numpy(fixed_, spacing=(1., 1.))
        BL0 = ants.from_numpy(nib.load(BL0_N).get_fdata(), spacing=(1, 1))
        BL2 = ants.from_numpy(nib.load(BL2_N).get_fdata(), spacing=(1., 1.))
        CMPFIL = ants.from_numpy(nib.load(CMPFIL_N).get_fdata(), spacing=(1, 1))
        
        move_t = 1-move_
        fixed_t = 1-fixed_
        
        MOVE_T = ants.from_numpy(move_t, spacing=(1, 1))
        FIXED_T = ants.from_numpy(fixed_t, spacing=(1., 1.))
    
    
    if False:
        MOVE_2 = ants.iMath_histogram_equalization(ants.from_numpy(nib.load(MOVE_N).get_fdata(), spacing=(1, 1)), alpha=0.1, beta=0.9)

        reg_cmp_2_bl_3 = ants.registration(fixed=FIXED, moving=MOVE_2, type_of_transform='ish_state2',
                                             initial_transform=PRETRAFO,
                                             BL0=BL0, BL2=BL2,CMPFIL=CMPFIL,
                                             outprefix=POSTTRAFO, 
                                             write_composite_transform=1, verbose=True)
        
    
        reg_cmp_2_bl_3 = ants.registration(fixed=FIXED_T, moving=MOVE_T, type_of_transform='ish_state2',
                                                 initial_transform=PRETRAFO,
                                                 BL0=BL0, BL2=BL2,CMPFIL=CMPFIL,
                                                 outprefix=POSTTRAFO, 
                                                 write_composite_transform=1, verbose=True)

    
    reg_cmp_2_bl_3 = ants.registration(fixed=FIXED, moving=MOVE, type_of_transform='ish_state2',
                                             initial_transform=PRETRAFO,
                                             BL0=BL0, BL2=BL2,CMPFIL=CMPFIL,
                                             outprefix=POSTTRAFO, 
                                             write_composite_transform=1, verbose=True)
    
    print('reg_cmp_2_bl_3', 'done')
    
    
    warped3 = ants.apply_transforms(fixed=FIXED,
                                  moving=MOVE,
                                  transformlist=reg_cmp_2_bl_3['fwdtransforms'],
                                  interpolator='linear',
                                  defaultvalue=1,
                                  verbose=True)

    #bl_ants.plot(overlay=warped3, overlay_alpha=0.3)

    ants.image_write(warped3, OUT)




def main():
        
    parser = argparse.ArgumentParser(description='2d ish to bl registration state 2')
    parser.add_argument('--PRETRAFO', action='store', dest='PRETRAFO')
    parser.add_argument('--POSTTRAFO', action='store', dest='POSTTRAFO')
    parser.add_argument('--BL0_N', action='store', dest='BL0_N')
    parser.add_argument('--BL2_N', action='store', dest='BL2_N')
    parser.add_argument('--FIXED_N', action='store', dest='FIXED_N')
    parser.add_argument('--CMPFIL_N', action='store', dest='CMPFIL_N')
    parser.add_argument('--MOVE_N', action='store', dest='MOVE_N')
    parser.add_argument('--OUT', action='store', dest='OUT')
    args = parser.parse_args()

    run_reg(args.PRETRAFO, args.POSTTRAFO, args.BL0_N, args.BL2_N, args.FIXED_N, args.CMPFIL_N, args.MOVE_N, args.OUT)

    
if __name__ == '__main__':
    main()
    
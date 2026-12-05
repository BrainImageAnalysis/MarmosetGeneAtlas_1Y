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



def run_reg(POSTTRAFO, OUT, fixed_n, move_n):
    
    print('move_n:{}, fixed_n:{}'.format(move_n,fixed_n))
    # load images

    if False:
        MOVE = ants.image_read(move_n)
        FIXED = ants.image_read(fixed_n)

    if True:
        move_ = nib.load(move_n).get_fdata()
        fixed_ = nib.load(fixed_n).get_fdata()
        
        #move_t = 1-move_
        #fixed_t = 1-fixed_
        
        MOVE = ants.from_numpy(move_, spacing=(1, 1))
        FIXED = ants.from_numpy(fixed_, spacing=(1., 1.))
        #MOVE_T = ants.from_numpy(move_t, spacing=(1, 1))
        #FIXED_T = ants.from_numpy(fixed_t, spacing=(1., 1.))
        #MOVE_2 = ants.iMath_histogram_equalization(ants.from_numpy(move_, spacing=(1, 1)), alpha=0.1, beta=0.9)

        
    affineinit = ants.affine_initializer(FIXED, MOVE, txfn=POSTTRAFO.replace('trafo_','trafo_affineinit_')+'.txt')        
    reg_cmp_2_bl_1 = ants.registration(fixed=FIXED, moving=MOVE, type_of_transform='ish_affineinit_state0',
                                       initial_transform = affineinit, outprefix=POSTTRAFO)


    tx = reg_cmp_2_bl_1['fwdtransforms']
    warped1 = ants.apply_transforms(fixed=FIXED,
                                          moving=MOVE,
                                          transformlist=reg_cmp_2_bl_1['fwdtransforms'],
                                          interpolator='linear',
                                          defaultvalue=1,
                                          # only affine can be inverted, for SyN it will raise an error
                                          #whichtoinvert=[False,False,False,False],
                                          #compose=odir_trafo+'trafo_'+FNAME[:-7]+'Composite',
                                          verbose=False)

    ants.image_write(warped1, OUT)

    #FIXED.plot(overlay=warped1, overlay_alpha=0.5)
    



def main():
    parser = argparse.ArgumentParser(description='2d ish to bl registration state 0 with affine initializer')
    parser.add_argument('--POSTTRAFO', action='store', dest='POSTTRAFO')
    parser.add_argument('--OUT', action='store', dest='OUT')
    parser.add_argument('--fixed_n', action='store', dest='fixed_n')
    parser.add_argument('--move_n', action='store', dest='move_n')
    args = parser.parse_args()

    print('maybe working',args.POSTTRAFO, args.OUT, args.fixed_n, args.move_n)
    
    run_reg(args.POSTTRAFO, args.OUT, args.fixed_n, args.move_n)
    

if __name__ == '__main__':
    main()
    
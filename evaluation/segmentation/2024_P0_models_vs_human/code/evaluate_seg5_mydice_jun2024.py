import os
import glob
import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import csv
import sklearn.metrics
import torch
import cv2

from skimage.transform import rescale
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu

def mydice(seg, gt):
    #alpha = 0.00001
    
    dice_score = torch.sum(seg[gt==1.])*2. / (torch.sum(seg) + torch.sum(gt))  # + alpha
    
    #print(dice_score)
    return dice_score

def main():
    # prepare directories and files
    im_iroot = '/home/username/shimogori/shimogori_P0/data/for_evaluation/image/'
    gt_iroot = '/home/username/shimogori/shimogori_P0/data/for_evaluation/label/'
    
    model_iroot = '/home/username/shimogori/shimogori_P0/data/for_evaluation/model_outputs/'
    model_parents = sorted(glob.glob(model_iroot+'/2*/'))
    #seg_idirs = sorted([seg_iroot+x+'/1thresholded/1png/' for x in os.listdir(seg_iroot) if '20' in x])
    #glob.glob(seg_idirs[5]+'/*/*/')
    char_iroot = '/home/username/shimogori/shimogori_P0/data/for_evaluation/model_outputs/202308_charunet3d/'
    swin2_iroot = '/home/username/shimogori/shimogori_P0/data/for_evaluation/model_outputs/202311_swinunetr2d/'
    unet2_iroot = '/home/username/shimogori/shimogori_P0/data/for_evaluation/model_outputs/202311_unet2d/'
    unet3_iroot = '/home/username/shimogori/shimogori_P0/data/for_evaluation/model_outputs/202311_unet3d/'
    cont_no_iroot = '/home/username/shimogori/shimogori_P0/data/for_evaluation/model_outputs/202406_contrastive_nopretrain/'
    cont_no_r1_iroot = '/home/username/shimogori/shimogori_P0/data/for_evaluation/model_outputs/202406_contrastive_nopretrain_reweighted/'
    cont_no_r2_iroot = '/home/username/shimogori/shimogori_P0/data/for_evaluation/model_outputs/202406_contrastive_nopretrain_reweighted2/'
    cont_w_iroot = '/home/username/shimogori/shimogori_P0/data/for_evaluation/model_outputs/202406_contrastive_wpretrain/'
    cont_w_r1_iroot = '/home/username/shimogori/shimogori_P0/data/for_evaluation/model_outputs/202406_contrastive_wpretrain_reweighted/'
    cont_w_r2_iroot = '/home/username/shimogori/shimogori_P0/data/for_evaluation/model_outputs/202406_contrastive_wpretrain_reweighted2/'

    char_ds = sorted(glob.glob(char_iroot+'/*/'))
    char_ds = char_ds[:-1]
    s2_ds = sorted(glob.glob(swin2_iroot+'/*/'))
    u2_ds = sorted(glob.glob(unet2_iroot+'/*/'))
    u3_ds = sorted(glob.glob(unet3_iroot+'/*/'))
    cn_ds = sorted(glob.glob(cont_no_iroot+'/*/'))
    cnr1_ds = sorted(glob.glob(cont_no_r1_iroot+'/*/'))
    cnr2_ds = sorted(glob.glob(cont_no_r2_iroot+'/*/'))
    cw_ds = sorted(glob.glob(cont_w_iroot+'/*/'))
    cwr1_ds = sorted(glob.glob(cont_w_r1_iroot+'/*/'))
    cwr2_ds = sorted(glob.glob(cont_w_r2_iroot+'/*/'))

    #s2_f = []
    #[s2_f.extend(sorted(glob.glob(x+'/*/*.png'))) for x in s2_ds]
    eg_f = sorted(glob.glob(s2_ds[0]+'/*/*.png'))
    len(eg_f)


    manual_idir = '/home/username/shimogori/shimogori_adult/evaluation/segmentation/2024_P0_models_vs_human/data/run2_202312/1png/'
    #manual_cmps = sorted(glob.glob(manual_idir+'*/*/*/'))
    manual_f = sorted(glob.glob(manual_idir+'/*/*/*.png'))




    
    dice_all = []#pd.DataFrame()
    #dice_all = pd.DataFrame(['fname', 'manual','u2','u3','s2','charunet','cw','cwr1','cwr2','cn','cnr1','cnr2'])


    for z in range(len(eg_f)):
        #clear_output(wait=True)
        
    
        #z=20
        ider = eg_f[z].split('fold')[-1][3:]
        print(f'{z, ider}')
    
        # load images
        gt = cv2.imread(gt_iroot+ider)
        gt = gt[:,gt.shape[1]//2:]
        gt = rgb2gray(gt)
        gt = rescale(gt, 0.5)
        thresh_gt = threshold_otsu(gt)
        gt = (gt > thresh_gt)*1.
        #plt.imshow(gt)
        #plt.show()
        
        char_all = []
        for i in range(len(char_ds)):
            char_all.append(cv2.imread(char_ds[i]+ider))
        char = np.average(np.array(char_all), axis=0)
        char = rgb2gray(char)
        char = char[:,char.shape[1]//2:]
        char = rescale(char, 0.5)
        thresh_char = threshold_otsu(char)
        char = (char > thresh_char)*1.
        #plt.imshow(char)
        #plt.show()
        
        s2_all = []
        for i in range(len(s2_ds)):
            s2_all.append(cv2.imread(s2_ds[i]+ider))
        s2 = np.average(np.array(s2_all), axis=0)
        s2 = rgb2gray(s2)
        s2 = s2[:,s2.shape[1]//2:]
        s2 = rescale(s2, 0.5)
        thresh_s2 = threshold_otsu(s2)
        s2 = (s2 > thresh_s2)*1.
        #plt.imshow(s2)
        #plt.show()
        
        u2_all = []
        for i in range(len(u2_ds)):
            u2_all.append(cv2.imread(u2_ds[i]+ider))
        u2 = np.average(np.array(u2_all), axis=0)
        u2 = rgb2gray(u2)
        u2 = u2[:,u2.shape[1]//2:]
        u2 = rescale(u2, 0.5)
        thresh_u2 = threshold_otsu(u2)
        u2 = (u2 > thresh_u2)*1.
        #plt.imshow(u2)
        #plt.show()
        
        u3_all = []
        for i in range(len(u3_ds)):
            u3_all.append(cv2.imread(u3_ds[i]+ider))
        u3 = np.average(np.array(u3_all), axis=0)
        u3 = rgb2gray(u3)
        u3 = u3[:,u3.shape[1]//2:]
        u3 = rescale(u3, 0.5)
        thresh_u3 = threshold_otsu(u3)
        u3 = (u3 > thresh_u3)*1.
        #plt.imshow(u3)
        #plt.show()
        
        cn_all = []
        for i in range(len(cn_ds)):
            cn_all.append(cv2.imread(cn_ds[i]+ider))
        cn = np.average(np.array(cn_all), axis=0)
        cn = rgb2gray(cn)
        cn = cn[:,cn.shape[1]//2:]
        cn = rescale(cn, 0.5)
        thresh_cn = threshold_otsu(cn)
        cn = (cn > thresh_cn)*1.
        #plt.imshow(cn)
        #plt.show()
        
        cnr1_all = []
        for i in range(len(cnr1_ds)):
            cnr1_all.append(cv2.imread(cnr1_ds[i]+ider))
        cnr1 = np.average(np.array(cnr1_all), axis=0)
        cnr1 = rgb2gray(cnr1)
        cnr1 = cnr1[:,cnr1.shape[1]//2:]
        cnr1 = rescale(cnr1, 0.5)
        thresh_cnr1 = threshold_otsu(cnr1)
        cnr1 = (cnr1 > thresh_cnr1)*1.
        #plt.imshow(cnr1)
        #plt.show()
        
        cnr2_all = []
        for i in range(len(cnr2_ds)):
            cnr2_all.append(cv2.imread(cnr2_ds[i]+ider))
        cnr2 = np.average(np.array(cnr2_all), axis=0)
        cnr2 = rgb2gray(cnr2)
        cnr2 = cnr2[:,cnr2.shape[1]//2:]
        cnr2 = rescale(cnr2, 0.5)
        thresh_cnr2 = threshold_otsu(cnr2)
        cnr2 = (cnr2 > thresh_cnr2)*1.
        #plt.imshow(cnr2)
        #plt.show()
        
        cw_all = []
        for i in range(len(cw_ds)):
            cw_all.append(cv2.imread(cw_ds[i]+ider))
        cw = np.average(np.array(cw_all), axis=0)
        cw = rgb2gray(cw)
        cw = cw[:,cw.shape[1]//2:]
        cw = rescale(cw, 0.5)
        thresh_cw = threshold_otsu(cw)
        cw = (cw > thresh_cw)*1.
        #plt.imshow(cw)
        #plt.show()
        
        cwr1_all = []
        for i in range(len(cwr1_ds)):
            cwr1_all.append(cv2.imread(cwr1_ds[i]+ider))
        cwr1 = np.average(np.array(cwr1_all), axis=0)
        cwr1 = rgb2gray(cwr1)
        cwr1 = cwr1[:,cwr1.shape[1]//2:]
        cwr1 = rescale(cwr1, 0.5)
        thresh_cwr1 = threshold_otsu(cwr1)
        cwr1 = (cwr1 > thresh_cwr1)*1.
        #plt.imshow(cwr1)
        #plt.show()
        
        cwr2_all = []
        for i in range(len(cwr2_ds)):
            cwr2_all.append(cv2.imread(cwr2_ds[i]+ider))
        cwr2 = np.average(np.array(cwr2_all), axis=0)
        cwr2 = rgb2gray(cwr2)
        cwr2 = cwr2[:,cwr2.shape[1]//2:]
        cwr2 = rescale(cwr2, 0.5)
        thresh_cwr2 = threshold_otsu(cwr2)
        cwr2 = (cwr2 > thresh_cwr2)*1.
        #plt.imshow(cwr2)
        #plt.show()
    
        # for manual 
        cmp = ider.split('/')[0].split('_')[0]
        str_z = ider.split('/')[1].split('.png')[0]
        
        manual_f_ls = [s for s in manual_f if cmp in s and str_z in s]
        manual_all = []
        for i in range(len(manual_f_ls)):
            manual_all.append(cv2.imread(manual_f_ls[i]))
        man = np.average(np.array(manual_all), axis=0)
        man = rgb2gray(man)
        man = man[:man.shape[0]//2,:]
        thresh_man = threshold_otsu(man)
        man = np.rot90((man > thresh_man)*1., k=3)
        #plt.imshow(man)
        #plt.show()
        #np.unique(man), man.shape
    
        # calculate dice
        if torch.sum(torch.from_numpy(gt)) > 0.:
            dice_man = mydice(torch.from_numpy(man.copy()), torch.from_numpy(gt.copy()))
            dice_u3 = mydice(torch.from_numpy(u3.copy()), torch.from_numpy(gt.copy()))
            dice_u2 = mydice(torch.from_numpy(u2.copy()), torch.from_numpy(gt.copy()))
            dice_s2 = mydice(torch.from_numpy(s2.copy()), torch.from_numpy(gt.copy()))
            dice_char = mydice(torch.from_numpy(char.copy()), torch.from_numpy(gt.copy()))
            
            dice_cw = mydice(torch.from_numpy(cw.copy()), torch.from_numpy(gt.copy()))
            dice_cwr1 = mydice(torch.from_numpy(cwr1.copy()), torch.from_numpy(gt.copy()))
            dice_cwr2 = mydice(torch.from_numpy(cwr2.copy()), torch.from_numpy(gt.copy()))
            dice_cn = mydice(torch.from_numpy(cn.copy()), torch.from_numpy(gt.copy()))
            dice_cnr1 = mydice(torch.from_numpy(cnr1.copy()), torch.from_numpy(gt.copy()))
            dice_cnr2 = mydice(torch.from_numpy(cnr2.copy()), torch.from_numpy(gt.copy()))
           
                
            #dice_df = pd.DataFrame({'fname':[ider], 'manual': [dice_man.item()], 'u2': [dice_u2.item()], 'u3': [dice_u3.item()], \
            #                        's2': [dice_s2.item()], 'charunet': [dice_char.item()],'cw': [dice_cw.item()], \
            #                        'cwr1': [dice_cwr1.item()],'cwr2': [dice_cwr2.item()],  'cn': [dice_cn.item()], \
            #                        'cnr1': [dice_cnr1.item()],'cnr2': [dice_cnr2.item()]})  #  'swin3d_nohm': [dice_u3n.item()]

            dice_all.append([ider, dice_man.item(), dice_u2.item(), dice_u3.item(), dice_s2.item(),\
                             dice_char.item(), dice_cw.item(), dice_cwr1.item(), dice_cwr2.item(), \
                             dice_cn.item(), dice_cnr1.item(), dice_cnr2.item()])
        
            
        else:
            print('gt sum is 0')
            #dice_df = pd.DataFrame({'fname':[ider], 'manual': [np.nan], 'u2': [np.nan], 'u3': [np.nan], 's2': [np.nan], \
            #                'charunet': [np.nan],'cw': [np.nan],'cwr1': [np.nan],'cwr2': [np.nan], \
            #                'cn': [np.nan],'cnr1': [np.nan],'cnr2': [np.nan]})
            dice_all.append([ider, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,np.nan,np.nan,np.nan])



        #dice_all.append(dice_df)
        #dice_all.loc[z] = [dice_df]

    dice_all_df = pd.DataFrame(dice_all, columns=['fname', 'manual','u2','u3','s2','charunet','cw','cwr1','cwr2','cn','cnr1','cnr2'])
    #dice_all_df = pd.DataFrame(dice_all, columns=['fname','manual','','','','','','','','','','',''])
    dice_all_df.to_csv('/home/username/shimogori/shimogori_adult/evaluation/segmentation/2024_P0_models_vs_human/results/from_script/0metrics2024.csv')
    #with open('/home/username/shimogori/shimogori_adult/evaluation/segmentation/2024_P0_models_vs_human/results/from_script/0metrics2024.txt','w') as f:
    #    for line in dice_all:
    #        f.write(f"{line}\n")

        
if __name__ == '__main__':
    main()
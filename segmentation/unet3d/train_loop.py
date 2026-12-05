#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov  2 10:33:19 2023

@author: charissa
"""
import os
import time
from datetime import date

import torch
from torch.utils.tensorboard import SummaryWriter

import monai
from monai.config import print_config
from monai.losses import DiceLoss
from monai.networks.nets import UNet
from monai.transforms import (
    Activations,
    AsDiscrete,
    Compose,
)
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric, GeneralizedDiceScore

import matplotlib.pyplot as plt




class TrainLoop():
    
    def __init__(self, train_loaders, val_loaders, device, max_epochs):
        print(f'in init -----------------------------------------------------')
        self.train_loaders = train_loaders
        self.val_loaders = val_loaders
        self.device = device
        self.nsplits = 5
        self.max_epochs = max_epochs
        
    def run_loop(self):
        print(f'in run_loop -------------------------------------------------')
        models = [self.trainer(i) for i in range(self.nsplits)]   
    
    def trainer(self, index):
        print(f'in train for {index} ----------------------------------------')
        # define model
        if False:
            model = monai.networks.nets.SwinUNETR(
                    img_size=(512,512,8), 
                    patch_size=(2,2,2),
                    depths=(2,2),
                    in_channels=3,
                    out_channels=1,
                    spatial_dims=3,
                ).to(self.device)
        
        if True:
            model = monai.networks.nets.UNet(
                    spatial_dims=3,
                    in_channels=3,
                    out_channels=1,
                    kernel_size=3,
                    up_kernel_size=3,
                    channels=(16,32,64),
                    strides=(2,2),
                    num_res_units=2,
                ).to(self.device)
    
            
        loss_function = DiceLoss(sigmoid=True)  #, to_onehot_y=True
        
        optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    
        post_label = AsDiscrete(to_onehot=2)
        post_pred = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.51)])
        
        dice_metric = DiceMetric(include_background=False, reduction="mean", get_not_nans=False)
        dice_metric_batch = DiceMetric(include_background=False, reduction="mean_batch", get_not_nans=False)
        dice_metric_train = DiceMetric(include_background=False, reduction="mean", get_not_nans=False)
        dice_metric_batch_train = DiceMetric(include_background=False, reduction="mean_batch", get_not_nans=False)
    
        val_interval = 2
        clear_interval = 3
    
        best_metric = -1
        best_metric_epoch = -1
        epoch_loss_values = list()
        train_loss_ls = []
    
        metric_values = []
        metric_values_train = []
    
        metric_batch_values_ch1 = []
        metric_batch_values_ch1_train = []
        
        #max_epochs=150
        
        # naming
        today = date.today()
        today = today.strftime("%Y%m%d")
        whattime = time.strftime('%H%M')
        print("today:", today)
    
        specs = today+'_unet3d_diceloss_epochs_'+str(self.max_epochs)+'_fold_'+str(index)+'_slurmed'
    
        workdir = '/home/username/shimogori/shimogori_adult/segmentation/runs/'
        odir = workdir+today+'_'+whattime+'_unet3d_wtransforms_slurmed_onministack/'
        os.makedirs(odir, exist_ok=True)
        
        odir_val_ims = odir+'/val_ims/'
        os.makedirs(odir_val_ims, exist_ok=True)
        
        best_model_path = odir+specs+'_bestmodel.pth'
        last_model_path = odir+specs+'_lastmodel.pth'
    
         # Create a summary writer
        writer = SummaryWriter()
    
    
        for epoch in range(self.max_epochs):
            print("-" * 10)
            print(f"epoch {epoch + 1}/{self.max_epochs}")
            model.train()
            epoch_loss = 0
            step = 0
            for batch_data in self.train_loaders[index]:
                step += 1
                inputs, labels = batch_data[0].to(self.device), batch_data[1].to(self.device)  
                optimizer.zero_grad()
                outputs = model(inputs)  # bchwd
    
                #print(f'outputs: {outputs.shape, outputs.max()}, \nlabels: {labels.shape, labels.max()}')     
        
                # inputs to loss have to be bchw[z] 
                #loss = loss_function(outputs[:,1:2,0,:,:], labels[:,1:2,1,:,:])  # ok
                loss = loss_function(outputs, labels)
                #print(outputs[:,:,0,:,:].shape, labels[:,:,1,:,:].shape)
                
                loss.backward()
    
                #writer.add_scalar("Loss/train", loss.item(), epoch)
    
                # from henrik, in case of exploding gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=2.0,norm_type=2)
    
                # add the gradient values to Tensorboard
                #for name, param in model.named_parameters():
                #    writer.add_histogram(name + '/grad', param.grad, global_step=step)
                
                optimizer.step()
                
                epoch_loss += loss.item()
                epoch_len = len(self.train_loaders[index]) // self.train_loaders[index].batch_size
                train_loss_ls.append(loss.item())
            epoch_loss /= step
            epoch_loss_values.append(epoch_loss)
            print(f"epoch {epoch + 1} average loss: {epoch_loss:.4f}")
            #writer.add_scalar("Epoch Loss/train", epoch_loss, epoch)
    
            if (epoch + 1) % val_interval == 0:
                model.eval()
                with torch.no_grad():
                    
                    
                    ### for validation data to test on unseen data ###
                    val_images = None
                    val_labels = None
                    val_outputs = None
                    for val_data in self.val_loaders[index]:
                        val_images, val_labels = val_data[0].to(self.device), val_data[1].to(self.device)
                        roi_size = (512,512,8)  
                        sw_batch_size = 1
                        val_outputs = sliding_window_inference(val_images, roi_size, sw_batch_size, model, mode='constant')
    
                        val_labels_convert = post_label(val_labels)
                        val_outputs_convert = post_pred(val_outputs)
                        
                        if False:
                            val_labels_ls = decollate_batch(val_labels)
                            val_labels_convert = [post_label(val_labels_tensor) for val_labels_tensor in val_labels_ls]
                            val_outputs_ls = decollate_batch(val_outputs)
                            val_outputs_convert = [post_pred(val_outputs_tensor) for val_outputs_tensor in val_outputs_ls]
    
                        if False:
                            dice_metric(y_pred=torch.unsqueeze(val_outputs_convert[0], dim=0), y=torch.unsqueeze(val_labels_convert[0], dim=0))
                            dice_metric_batch(y_pred=torch.unsqueeze(val_outputs_convert[0], dim=0), y=torch.unsqueeze(val_labels_convert[0], dim=0))
    
                        dice_metric(y_pred=torch.unsqueeze(val_outputs_convert[0,...], dim=0), y=torch.unsqueeze(val_labels_convert[1,...], dim=0))
                        dice_metric_batch(y_pred=torch.unsqueeze(val_outputs_convert[0,...], dim=0), y=torch.unsqueeze(val_labels_convert[1,...], dim=0))
                        
                    # aggregate the final mean dice result
                    metric = dice_metric.aggregate().item()
                    metric_values.append(metric)
                    metric_batch = dice_metric_batch.aggregate()
                    metric_batch_values_ch1.append(metric_batch[0])
                    #metric_batch_values_ch1.append(metric_batch[1])
                   
                    print(f'metric: {metric}, metric_batch: {metric_batch}')
    
                    #writer.add_scalar("Metric/val", metric, epoch)
    
                    # reset the status for next validation round
                    dice_metric.reset()
                    dice_metric_batch.reset()
    
                    
                    plt.subplot(1,3,1)
                    plt.imshow(torch.permute(val_images[0,:,:,:,2].detach().cpu(),(1,2,0)))
                    plt.title('x')
                    plt.subplot(1,3,2)
                    plt.imshow(val_labels[0,0,:,:,2].detach().cpu())
                    plt.title('y')
                    plt.subplot(1,3,3)
                    plt.imshow(torch.sigmoid(val_outputs)[0,0,:,:,2].detach().cpu())
                    plt.title('yhat')
                    plt.suptitle('train, epoch '+str(epoch))
                    plt.tight_layout()
                    if epoch < 10:
                        plt.savefig(odir_val_ims+'epoch00'+str(epoch)+'_val.png')
                    elif epoch < 100:
                        plt.savefig(odir_val_ims+'epoch0'+str(epoch)+'_val.png')
                    else:
                        plt.savefig(odir_val_ims+'epoch'+str(epoch)+'_val.png')
                        
                    #plt.show()
                    
                    if metric_batch[0] > best_metric:
                        best_metric = metric
                        best_metric_epoch = epoch + 1
                        torch.save(model.state_dict(), best_model_path)
                        print("saved new best metric model for metric:"+ str(metric))
                    print(
                        "current epoch: {} current mean dice: {:.4f} best mean dice: {:.4f} at epoch {}".format(
                            epoch + 1, metric, best_metric, best_metric_epoch
                        )
                    )
                    
                    
                    
                    
                    ### for training data to see if metric is improving as it should ###
                    train_images_train = None
                    train_labels_train = None
                    train_outputs_train = None
                    
                    for train_data in self.train_loaders[index]:
                        train_images, train_labels = train_data[0].to(self.device), train_data[1].to(self.device)
                        roi_size = (512,512,8)  
                        sw_batch_size = 1
                        train_outputs = sliding_window_inference(train_images, roi_size, sw_batch_size, model, mode='constant')
    
                        #print(f'train_labels: {train_labels.shape}')
                        train_labels_convert = post_label(train_labels[0:1,...])
                        train_outputs_convert = post_pred(train_outputs)
                        
                        dice_metric_train(y_pred=torch.unsqueeze(train_outputs_convert[0,...], dim=0), y=torch.unsqueeze(train_labels_convert[1,...], dim=0))
                        dice_metric_batch_train(y_pred=torch.unsqueeze(train_outputs_convert[0,...], dim=0), y=torch.unsqueeze(train_labels_convert[1,...], dim=0))
                        
                    # aggregate the final mean dice result
                    metric_train = dice_metric_train.aggregate().item()
                    metric_values_train.append(metric_train)
                    metric_batch_train = dice_metric_batch_train.aggregate()
                    metric_batch_values_ch1_train.append(metric_batch_train[0])
                    #metric_batch_values_ch1.append(metric_batch[1])
                   
                    print(f'metric_train: {metric_train}, metric_batch_train: {metric_batch_train}')
    
                    #writer.add_scalar("Metric/val", metric, epoch)
    
                    # reset the status for next validation round
                    dice_metric_train.reset()
                    dice_metric_batch_train.reset()
    
                    
                    plt.subplot(1,3,1)
                    plt.imshow(torch.permute(train_images[0,:,:,:,2].detach().cpu(),(1,2,0)))
                    plt.title('x')
                    plt.subplot(1,3,2)
                    plt.imshow(train_labels[0,0,:,:,2].detach().cpu())
                    plt.title('y')
                    plt.subplot(1,3,3)
                    plt.imshow(torch.sigmoid(train_outputs)[0,0,:,:,2].detach().cpu())
                    plt.title('yhat')
                    plt.suptitle('validation on training images')
                    plt.tight_layout()
                    if epoch < 10:
                        plt.savefig(odir_val_ims+'epoch00'+str(epoch)+'_train.png')
                    elif epoch < 100:
                        plt.savefig(odir_val_ims+'epoch0'+str(epoch)+'_train.png')
                    else:
                        plt.savefig(odir_val_ims+'epoch'+str(epoch)+'_train.png')
                    #plt.show()
    
    
    
            #if (epoch + 1) % clear_interval == 0:
            #    clear_output(wait=True)
    
        print(f"train completed, last_metric: {metric:.4f} at epoch: {epoch}")
        
        torch.save(model.state_dict(), last_model_path)
    
        with open(odir+specs+'_epoch_loss_values.txt','w') as f:
            for line in epoch_loss_values:
                f.write(f"{line}\n")
        plot_loss(epoch_loss_values, 'epoch_loss_values', index, odir, specs)
    
        with open(odir+specs+'_train_loss_ls.txt','w') as g:
            for line in train_loss_ls:
                g.write(f"{line}\n")
        plot_loss(train_loss_ls, 'train_loss_ls', index, odir, specs)
    
        with open(odir+specs+'_metric_ls.txt','w') as h:
            for line in metric_values:
                h.write(f"{line}\n")
        plot_loss(metric_values, 'metric_values', index, odir, specs)

        with open(odir+specs+'_metric_ls_train.txt','w') as h:
            for line in metric_values_train:
                h.write(f"{line}\n")
        plot_loss(metric_values_train, 'metric_values_train', index, odir, specs)
    
        
        #metric_batch_values_ch0_detached = [x.detach().cpu() for x in metric_batch_values_ch0]
        metric_batch_values_ch1_detached = [x.detach().cpu() for x in metric_batch_values_ch1]
        metric_batch_values_ch1_detached_train = [x.detach().cpu() for x in metric_batch_values_ch1_train]
        
        if False:
            with open(odir+specs+'_metric_batch_values_ch0.txt','w') as h:
                for line in metric_batch_values_ch0_detached:
                    h.write(f"{line}\n")
            plot_loss(metric_batch_values_ch0_detached, 'metric_batch_values_ch0', index, odir, specs)
    
        with open(odir+specs+'_metric_batch_values_ch1.txt','w') as h:
            for line in metric_batch_values_ch1_detached:
                h.write(f"{line}\n")
        plot_loss(metric_batch_values_ch1_detached, 'metric_batch_values_ch1', index, odir, specs)

        with open(odir+specs+'_metric_batch_values_ch1_train.txt','w') as h:
            for line in metric_batch_values_ch1_detached_train:
                h.write(f"{line}\n")
        plot_loss(metric_batch_values_ch1_detached_train, 'metric_batch_values_ch1_train', index, odir, specs)
    
        # keep record of which images were used for training and which images were used for testing
        with open(odir+specs+'0_model.txt','w') as g:
            g.write(f'{model}')
    
        #writer.flush()
        #writer.close()
        
        return model


def plot_loss(loss_ls, name, index, odir, specs):
        plt.plot(loss_ls)
        plt.title(name+', fold '+str(index))
        plt.tight_layout()
        plt.savefig(odir+specs+'_'+name+'.jpg')
        plt.show()   
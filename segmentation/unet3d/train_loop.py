#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training loop of the 3D U-Net: train one model per cross-validation fold, validate with the Dice
metric, and save the model weights, loss values and metric values.

Called by segmentation_train.py:
  TrainLoop(train_loaders, val_loaders, device, max_epochs=300).run_loop()

Input: the training and validation dataloaders of ishloader.py, one pair per fold.
  A sample is a ministack of 8 consecutive sections; the last axis is the section axis.
  Training batch: images [4, 3, 512, 512, 8] (RGB, values 0 to 1) and labels [4, 1, 512, 512, 8]
  (0 = background, 1 = signal).
  Validation batch: one sample, [1, 3, 512, 512, 8] and [1, 1, 512, 512, 8].
Model: MONAI UNet with 3 spatial dimensions, 3 input channels (RGB), 1 output channel, feature
channels (16, 32, 64), strides (2, 2) and 2 residual units. The output is a logit; the sigmoid is
applied inside the loss and after inference.
Training: Dice loss, Adam with learning rate 1e-3, gradient norm clipped at 2. Every 2 epochs the Dice
is computed on the validation data and on the training data.

Output: one folder per fold,
  /home/username/shimogori/shimogori_adult/segmentation/runs/<date>_<time>_unet3d_wtransforms_slurmed_onministack/
<date> and <time> are the day and the time at which the training of the fold starts. With
<specs> = <date>_unet3d_diceloss_epochs_<max_epochs>_fold_<fold>_slurmed the folder holds:
  <specs>_bestmodel.pth                      weights (state dict) with the best validation Dice
  <specs>_lastmodel.pth                      weights after the last epoch
  <specs>_epoch_loss_values.txt              mean loss of each epoch
  <specs>_train_loss_ls.txt                  loss of each training batch
  <specs>_metric_ls.txt                      Dice on the validation data ("mean" reduction)
  <specs>_metric_ls_train.txt                Dice on the training data ("mean" reduction)
  <specs>_metric_batch_values_ch1.txt        Dice on the validation data ("mean_batch" reduction)
  <specs>_metric_batch_values_ch1_train.txt  Dice on the training data ("mean_batch" reduction)
  <specs>_<name>.jpg                         plot of each of these lists (plot_loss)
  <specs>0_model.txt                         printed architecture of the model
  val_ims/epoch<NNN>_val.png, val_ims/epoch<NNN>_train.png
                                             image, label and prediction of one validation sample and
                                             of one training sample

Sibling packages: `unet2d/train_loop.py` builds the same U-Net with 2 spatial dimensions and uses
single sections; `swinunetr2d_nohistogrammatching/train_loop.py` builds a 2D SwinUNETR.
The training and validation steps are the same in the three files.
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
    """Train and validate one model per cross-validation fold (five folds)."""
    
    def __init__(self, train_loaders, val_loaders, device, max_epochs):
        """train_loaders, val_loaders: lists with one DataLoader per fold (ishloader.py).
        device: torch device of the model and the batches. max_epochs: number of epochs per fold.
        """
        print(f'in init -----------------------------------------------------')
        self.train_loaders = train_loaders
        self.val_loaders = val_loaders
        self.device = device
        self.nsplits = 5
        self.max_epochs = max_epochs
        
    def run_loop(self):
        """Train the five folds one after the other."""
        print(f'in run_loop -------------------------------------------------')
        models = [self.trainer(i) for i in range(self.nsplits)]   
    
    def trainer(self, index):
        """Train the model of fold `index` and write its outputs to disk (see the module docstring).

        Each epoch is one pass over the training batches. Every `val_interval` epochs the Dice is computed
        on the validation data and on the training data, a figure of one sample of each is saved, and the
        weights are saved when the validation Dice is the best so far. Returns the trained model.
        """
        print(f'in train for {index} ----------------------------------------')
        # model; its output is one logit map per sample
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
    
            
        # Dice loss on the sigmoid of the logits
        loss_function = DiceLoss(sigmoid=True)
        
        optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    
        # conversions for the Dice metric. Label: one-hot with 2 classes (0 = background, 1 = signal).
        # Prediction: sigmoid of the logits, then 1 where the value is at least 0.51.
        post_label = AsDiscrete(to_onehot=2)
        post_pred = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.51)])
        
        # Dice metrics of the validation data and of the training data, each with the "mean" reduction
        # (one value) and with the "mean_batch" reduction (one value per channel)
        dice_metric = DiceMetric(include_background=False, reduction="mean", get_not_nans=False)
        dice_metric_batch = DiceMetric(include_background=False, reduction="mean_batch", get_not_nans=False)
        dice_metric_train = DiceMetric(include_background=False, reduction="mean", get_not_nans=False)
        dice_metric_batch_train = DiceMetric(include_background=False, reduction="mean_batch", get_not_nans=False)
    
        # the Dice is computed every val_interval epochs
        val_interval = 2
        clear_interval = 3
    
        # best validation Dice, and the lists of loss and Dice values that are written to disk at the end
        best_metric = -1
        best_metric_epoch = -1
        epoch_loss_values = list()
        train_loss_ls = []
    
        metric_values = []
        metric_values_train = []
    
        metric_batch_values_ch1 = []
        metric_batch_values_ch1_train = []
        
        # names of the output folder and files; date and time are taken at the start of this fold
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
    
        # TensorBoard writer. It creates a log folder `runs/` in the working directory;
        # no values are written to it.
        writer = SummaryWriter()
    
    
        for epoch in range(self.max_epochs):
            print("-" * 10)
            print(f"epoch {epoch + 1}/{self.max_epochs}")
            # ---- training: one pass over the training batches ----
            model.train()
            epoch_loss = 0
            step = 0
            for batch_data in self.train_loaders[index]:
                step += 1
                # images [4, 3, 512, 512, 8], labels [4, 1, 512, 512, 8]
                inputs, labels = batch_data[0].to(self.device), batch_data[1].to(self.device)  
                optimizer.zero_grad()
                outputs = model(inputs)  # logits, same shape as the labels
    
                # prediction and label have the shape [B, 1, H, W, Z]
                loss = loss_function(outputs, labels)
                
                loss.backward()
    
                # clip the gradient norm, in case of exploding gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=2.0,norm_type=2)
                
                optimizer.step()
                
                epoch_loss += loss.item()
                epoch_len = len(self.train_loaders[index]) // self.train_loaders[index].batch_size
                train_loss_ls.append(loss.item())
            epoch_loss /= step
            epoch_loss_values.append(epoch_loss)
            print(f"epoch {epoch + 1} average loss: {epoch_loss:.4f}")
    
            if (epoch + 1) % val_interval == 0:
                model.eval()
                with torch.no_grad():
                    
                    
                    # ---- Dice on the validation data ----
                    val_images = None
                    val_labels = None
                    val_outputs = None
                    for val_data in self.val_loaders[index]:
                        val_images, val_labels = val_data[0].to(self.device), val_data[1].to(self.device)
                        roi_size = (512,512,8)  
                        sw_batch_size = 1
                        # the window has the size of one sample, so each sample is predicted in a single window
                        val_outputs = sliding_window_inference(val_images, roi_size, sw_batch_size, model, mode='constant')
    
                        # label [1, 1, H, W, Z] -> one-hot [2, 1, H, W, Z], the first axis is the class axis;
                        # logits -> binary prediction [1, 1, H, W, Z]
                        val_labels_convert = post_label(val_labels)
                        val_outputs_convert = post_pred(val_outputs)
                        
                        # Dice of the signal: binary prediction against class 1 of the one-hot label,
                        # both passed as [1, 1, H, W, Z]
                        dice_metric(y_pred=torch.unsqueeze(val_outputs_convert[0,...], dim=0), y=torch.unsqueeze(val_labels_convert[1,...], dim=0))
                        dice_metric_batch(y_pred=torch.unsqueeze(val_outputs_convert[0,...], dim=0), y=torch.unsqueeze(val_labels_convert[1,...], dim=0))
                        
                    # aggregate the final mean dice result
                    metric = dice_metric.aggregate().item()
                    metric_values.append(metric)
                    metric_batch = dice_metric_batch.aggregate()
                    metric_batch_values_ch1.append(metric_batch[0])
                   
                    print(f'metric: {metric}, metric_batch: {metric_batch}')
    
                    # reset the status for next validation round
                    dice_metric.reset()
                    dice_metric_batch.reset()
    
                    
                    # figure of the last validation sample of the loop,
                    # section with index 2 of its ministack:
                    # RGB image, label and prediction (sigmoid of the logits)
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
                    
                    # save the weights when the validation Dice is the best so far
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
                    
                    
                    
                    
                    # ---- Dice on the training data: the first sample of each training batch is scored ----
                    train_images_train = None
                    train_labels_train = None
                    train_outputs_train = None
                    
                    for train_data in self.train_loaders[index]:
                        train_images, train_labels = train_data[0].to(self.device), train_data[1].to(self.device)
                        roi_size = (512,512,8)  
                        sw_batch_size = 1
                        train_outputs = sliding_window_inference(train_images, roi_size, sw_batch_size, model, mode='constant')
    
                        # label of the first sample of the batch -> one-hot [2, 1, H, W, Z];
                        # logits of the whole batch -> binary prediction [4, 1, H, W, Z]
                        train_labels_convert = post_label(train_labels[0:1,...])
                        train_outputs_convert = post_pred(train_outputs)
                        
                        # Dice of the signal for the first sample of the batch, passed as [1, 1, H, W, Z]
                        dice_metric_train(y_pred=torch.unsqueeze(train_outputs_convert[0,...], dim=0), y=torch.unsqueeze(train_labels_convert[1,...], dim=0))
                        dice_metric_batch_train(y_pred=torch.unsqueeze(train_outputs_convert[0,...], dim=0), y=torch.unsqueeze(train_labels_convert[1,...], dim=0))
                        
                    # aggregate the final mean dice result
                    metric_train = dice_metric_train.aggregate().item()
                    metric_values_train.append(metric_train)
                    metric_batch_train = dice_metric_batch_train.aggregate()
                    metric_batch_values_ch1_train.append(metric_batch_train[0])
                   
                    print(f'metric_train: {metric_train}, metric_batch_train: {metric_batch_train}')
    
                    # reset the status for next validation round
                    dice_metric_train.reset()
                    dice_metric_batch_train.reset()
    
                    
                    # figure of the first sample of the last training batch of the loop,
                    # section with index 2 of its ministack:
                    # RGB image, label and prediction (sigmoid of the logits)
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
    
    
        print(f"train completed, last_metric: {metric:.4f} at epoch: {epoch}")
        
        # ---- after the last epoch: save the weights, the lists of values and their plots ----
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
    
        
        # move the "mean_batch" Dice values to the CPU before they are written
        metric_batch_values_ch1_detached = [x.detach().cpu() for x in metric_batch_values_ch1]
        metric_batch_values_ch1_detached_train = [x.detach().cpu() for x in metric_batch_values_ch1_train]
        
        with open(odir+specs+'_metric_batch_values_ch1.txt','w') as h:
            for line in metric_batch_values_ch1_detached:
                h.write(f"{line}\n")
        plot_loss(metric_batch_values_ch1_detached, 'metric_batch_values_ch1', index, odir, specs)

        with open(odir+specs+'_metric_batch_values_ch1_train.txt','w') as h:
            for line in metric_batch_values_ch1_detached_train:
                h.write(f"{line}\n")
        plot_loss(metric_batch_values_ch1_detached_train, 'metric_batch_values_ch1_train', index, odir, specs)
    
        # printed architecture of the model
        with open(odir+specs+'0_model.txt','w') as g:
            g.write(f'{model}')
        
        return model


def plot_loss(loss_ls, name, index, odir, specs):
        """Plot a list of values and save the figure as <odir><specs>_<name>.jpg.

        The values are drawn into the current matplotlib axes.
        """
        plt.plot(loss_ls)
        plt.title(name+', fold '+str(index))
        plt.tight_layout()
        plt.savefig(odir+specs+'_'+name+'.jpg')
        plt.show()   
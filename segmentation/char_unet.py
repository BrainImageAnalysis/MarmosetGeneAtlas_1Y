#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Feb 10 16:05:28 2022

@author: charissa
"""

import torch
import torch.nn as nn

def convbnrelu2(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding='same', bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        #nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding='same', bias=False),
        #nn.BatchNorm2d(out_channels),
        #nn.ReLU(inplace=True)
    )

#%% class UNet
class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, init_features=64):
        super(UNet, self).__init__()
        self.conv_down1 = convbnrelu2(in_channels, init_features)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # not sure if this is right
        self.conv_down2 = convbnrelu2(init_features, init_features*2)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # not sure if this is right    
        self.conv_down3 = convbnrelu2(init_features*2, init_features*4)
        self.maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # not sure if this is right
        self.conv_down4 = convbnrelu2(init_features*4, init_features*8)
        self.maxpool4 = nn.MaxPool2d(kernel_size=2, stride=2)  # not sure if this is right
        
        self.bottleneck = convbnrelu2(init_features*8, init_features*16)
        
        self.convT4 = nn.ConvTranspose2d(init_features*16, init_features*8, kernel_size=2, stride=2)##bn this
        self.conv_up4 = convbnrelu2((init_features*8)*2, init_features*8)
        
        self.convT3 = nn.ConvTranspose2d(init_features*8, init_features*4, kernel_size=2, stride=2)
        self.conv_up3 = convbnrelu2((init_features*4)*2, init_features*4)
        
        self.convT2 = nn.ConvTranspose2d(init_features*4, init_features*2, kernel_size=2, stride=2)
        self.conv_up2 = convbnrelu2((init_features*2)*2, init_features*2)
        
        self.convT1 = nn.ConvTranspose2d(init_features*2, init_features, kernel_size=2, stride=2)
        self.conv_up1 = convbnrelu2(init_features*2, init_features)   
        
        self.final_layer = nn.Conv2d(init_features, out_channels, kernel_size=1)
        
    def forward(self, x):
        enc1 = self.conv_down1(x)
        # print('enc1:', enc1.shape)
        enc2 = self.conv_down2(self.maxpool1(enc1))
        # print('enc2:', enc2.shape)
        enc3 = self.conv_down3(self.maxpool2(enc2))
        # print('enc3:', enc3.shape)
        enc4 = self.conv_down4(self.maxpool3(enc3))
        # print('enc4:', enc4.shape)
        
        bottleneck = self.bottleneck(self.maxpool4(enc4))
        # print('bottleneck:', bottleneck.shape)
                
        dec4 = self.convT4(bottleneck)
        # print('dec4:', dec4.shape)
        # print('enc4:', enc4.shape)
        dec4 = torch.cat([dec4, enc4], dim=1)
        # print('dec4:', dec4.shape)
        dec4 = self.conv_up4(dec4)
        # print('dec4:', dec4.shape)
        
        dec3 = self.convT3(dec4)
        dec3 = torch.cat([dec3, enc3], dim=1)
        dec3 = self.conv_up3(dec3)
        
        dec2 = self.convT2(dec3)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.conv_up2(dec2)
        
        dec1 = self.convT1(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.conv_up1(dec1)
        
        out = self.final_layer(dec1)
        out = torch.sigmoid(out)
        
        return(out)
    

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2D U-Net with four encoder and four decoder levels and a sigmoid output.

The file defines the model only: the convolution block `convbnrelu2` and the class `UNet`.
Input of the model: tensor [B, in_channels, H, W]; H and W are multiples of 16 (four 2 x 2 max-poolings).
Output of the model: tensor [B, out_channels, H, W] with values between 0 and 1.
"""

import torch
import torch.nn as nn

def convbnrelu2(in_channels, out_channels):
    """Block of a 3 x 3 convolution (stride 1, 'same' padding, no bias), batch normalization and ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding='same', bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )

class UNet(nn.Module):
    """2D U-Net.

    Encoder: four levels, each one convolution block (convbnrelu2) followed by a 2 x 2 max-pooling. The
    number of features doubles at each level, from init_features to 8 * init_features.
    Bottleneck: one convolution block with 16 * init_features features.
    Decoder: four levels, each a 2 x 2 transposed convolution, the concatenation with the encoder output
    of the same level, and one convolution block.
    Output: 1 x 1 convolution to out_channels, then sigmoid.
    """
    def __init__(self, in_channels=3, out_channels=1, init_features=64):
        super(UNet, self).__init__()
        # encoder
        self.conv_down1 = convbnrelu2(in_channels, init_features)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv_down2 = convbnrelu2(init_features, init_features*2)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv_down3 = convbnrelu2(init_features*2, init_features*4)
        self.maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv_down4 = convbnrelu2(init_features*4, init_features*8)
        self.maxpool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.bottleneck = convbnrelu2(init_features*8, init_features*16)
        
        # decoder; each convolution block takes the upsampled features and the encoder features
        self.convT4 = nn.ConvTranspose2d(init_features*16, init_features*8, kernel_size=2, stride=2)
        self.conv_up4 = convbnrelu2((init_features*8)*2, init_features*8)
        
        self.convT3 = nn.ConvTranspose2d(init_features*8, init_features*4, kernel_size=2, stride=2)
        self.conv_up3 = convbnrelu2((init_features*4)*2, init_features*4)
        
        self.convT2 = nn.ConvTranspose2d(init_features*4, init_features*2, kernel_size=2, stride=2)
        self.conv_up2 = convbnrelu2((init_features*2)*2, init_features*2)
        
        self.convT1 = nn.ConvTranspose2d(init_features*2, init_features, kernel_size=2, stride=2)
        self.conv_up1 = convbnrelu2(init_features*2, init_features)   
        
        # output layer
        self.final_layer = nn.Conv2d(init_features, out_channels, kernel_size=1)
        
    def forward(self, x):
        """x: [B, in_channels, H, W], H and W multiples of 16. Returns [B, out_channels, H, W], values 0 to 1."""
        # encoder
        enc1 = self.conv_down1(x)
        enc2 = self.conv_down2(self.maxpool1(enc1))
        enc3 = self.conv_down3(self.maxpool2(enc2))
        enc4 = self.conv_down4(self.maxpool3(enc3))
        
        bottleneck = self.bottleneck(self.maxpool4(enc4))
                
        # decoder: upsample, concatenate with the encoder output of the same level (skip connection), convolve
        dec4 = self.convT4(bottleneck)
        dec4 = torch.cat([dec4, enc4], dim=1)
        dec4 = self.conv_up4(dec4)
        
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
    

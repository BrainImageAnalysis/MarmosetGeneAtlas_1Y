#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset class of the supervised segmentation trainings.

Imported by swinunetr2d_nohistogrammatching/ishloader.py. unet2d/ishloader.py and unet3d/ishloader.py
define the same class themselves.
"""
from torch.utils.data import DataLoader, Dataset


class ishDataset_flex(Dataset):
    """Dataset of image and label tensors that are held in memory; item idx is the pair (image, label)."""

    def __init__(self, image_ls: list, label_ls: list):
        self.image_ls = image_ls
        self.label_ls = label_ls

    def __getitem__(self, idx):
        image, label = self.image_ls[idx], self.label_ls[idx]

        return image, label

    def __len__(self):
        return len(self.image_ls)

    # printed once, when the class is defined at import
    print("ishDataset_flex ok")

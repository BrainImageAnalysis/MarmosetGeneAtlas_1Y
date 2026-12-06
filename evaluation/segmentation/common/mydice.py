"""Dice score with a small constant in the denominator."""
import torch

def mydice(seg, gt):
    """Dice of a segmentation and a label (tensors of the same shape; gt is 1. inside the label):
    2 * sum(seg where gt == 1) / (sum(seg) + sum(gt) + alpha). alpha keeps the result defined when both are empty."""
    alpha = 0.00001
    
    dice_score = torch.sum(seg[gt==1.])*2. / (torch.sum(seg) + torch.sum(gt) + alpha)
    
    return dice_score
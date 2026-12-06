import torch

def mydice(seg, gt):
    alpha = 0.00001
    
    dice_score = torch.sum(seg[gt==1.])*2. / (torch.sum(seg) + torch.sum(gt) + alpha)
    
    return dice_score
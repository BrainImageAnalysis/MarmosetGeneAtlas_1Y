
from . import tools as tls
import torch
#from . import batch_mat as bmat
import math



def create_scale_augmentation(scale_facts,
                              n_samples,
                              def_interv = [[0.5,2],[1,1]]):
    
    aug_scales = {}
    n_scales = scale_facts.shape[1]
    dim = scale_facts.shape[0]
    for sidx in range(n_scales):
        #w = (n_scales - sidx - 1)/(n_scales-1)
        #w = 1-(sidx)/(n_scales-1)
        if n_scales == 1:
            w = 1
        else:
            w = 1-(sidx)/(n_scales-1)
            
        min_scale = (w*def_interv[0][0] + (1-w)*def_interv[1][0])
        max_scale = (w*def_interv[0][1] + (1-w)*def_interv[1][1])
        
        aug_scale = min_scale +  torch.rand([n_samples,dim])*(max_scale-min_scale)
        aug_scales[str(sidx)] = aug_scale
        
    return aug_scales


def create_flip_augmentation(scale_facts,n_samples,dims=[0,1,2]):
     #print("dims {}".format(dims))
     n_scales = scale_facts.shape[1]
     dim = scale_facts.shape[0]
     aug_flips = {}
     for sidx in range(n_scales):
         flips = torch.rand([n_samples,dim])
         aug_flips[str(sidx)] = 1.0*(flips > 0.5) - 1.0*(flips < 0.5)
         for d in range(dim):
             if d not in dims:
                 aug_flips[str(sidx)][:,d] = 1
     return aug_flips
 


def create_random_rot_params(
                        n_samples,
                        dim,
                        max_angle=45,
                        weights = [1,1,1]):
   if dim == 3:
       aug_rotation = torch.zeros([n_samples,4])
       aug_rotation[:,:3] = torch.randn(n_samples,3)
       aug_rotation[:,0] *=  weights[0]
       aug_rotation[:,1] *=  weights[1]
       aug_rotation[:,2] *=  weights[2]
       
       aug_rotation[:,3] = max_angle/360.0*math.pi*2*(1-2*torch.rand(n_samples))
    
   else:
       if type(max_angle) == list:
            angles = tls.tt(max_angle)
            aug_rotation = angles[torch.randint(0,angles.shape[0],[n_samples])][:,None]/360.0*math.pi*2
       else:
           aug_rotation = max_angle/360.0*math.pi*2*(1-2*torch.rand(n_samples,1))
       
   return aug_rotation



def create_random_scale_params(
                              n_samples,
                              dim,
                              scale_interv = [0.5,2]):
    
    min_scale = scale_interv[0]
    max_scale = scale_interv[1]
    
    aug_scale = min_scale +  torch.rand([n_samples,dim])*(max_scale-min_scale)        
    return aug_scale



def create_random_translation_params(
                              n_samples,
                              dim,
                              offset_interv):
    
    min_scale = tls.tt(offset_interv[0])[None,:]
    max_scale = tls.tt(offset_interv[1])[None,:]
    
    aug_scale = min_scale +  torch.rand([n_samples,dim])*(max_scale-min_scale)        
    return aug_scale

def create_random_flip_params(n_samples,
                              dim,
                              flip_dims=[0,1,2]):
    flips = torch.rand([n_samples,dim])
    aug_flips = 1.0*(flips > 0.5) - 1.0*(flips < 0.5)
    for d in range(dim):
        if d not in flip_dims:
            aug_flips[:,d] = 1
    return aug_flips


def create_random_shifts(
                              n_samples,
                              dim,
                              shifts):
    shifts =  1.0-2*torch.rand([n_samples,dim])*tls.tt(shifts)
    return shifts



def draw_augmentation_mat(augmentation,
                          n_samples,
                          dim,
                          device="cpu",
                          element_size=None,
                          aug_state={}):
     
     if "shared_aug" in augmentation and augmentation["shared_aug"] is not None and augmentation["shared_aug"] and "aug_mat" in aug_state:
        aug_mat = aug_state["aug_mat"].clone()
        return aug_mat,aug_state    
         
    
    # bm = bmat.batch_mat(dim,dtype = torch.float32,device=device)
     
     #aug_mat = bm.batch_identity(n_samples)
     aug_mat = torch.eye(dim+1).unsqueeze(0).repeat([n_samples,1,1]).to(device=device)
     
     if "A_pre" in augmentation and augmentation["A_pre"] is not None:
         aug_mat = torch.matmul(aug_mat,augmentation["A_pre"].to(device)) 
     
     
        
     if "A_flip" in augmentation  and augmentation["A_flip"] is not None:
       # assert(False)
        flips = create_random_flip_params(
                                        n_samples=n_samples,
                                        dim=dim,
                                        flip_dims=augmentation["A_flip"])
           
        
        #flip_mat = bm.diag_mat(flips)
        flip_mat = torch.diag_embed(tls.ext(flips)).to(device=device)
        aug_mat = torch.matmul(aug_mat,flip_mat)


     if "A_scale1" in augmentation and augmentation["A_scale1"] is not None:
        aug_scales = create_random_scale_params(
                                   n_samples=n_samples,
                                   dim=dim,
                                   scale_interv=augmentation["A_scale1"])
        
        #scale_mat = bm.diag_mat(aug_scales)
        scale_mat = torch.diag_embed(tls.ext(aug_scales)).to(device=device)
        aug_mat = torch.matmul(aug_mat,scale_mat)    
        
     if "A_rot1" in augmentation and augmentation["A_rot1"] is not None:
            aug_rotations = create_random_rot_params(
                                               n_samples=n_samples,
                                               dim=dim,
                                               max_angle=augmentation["A_rot1"]["angle"],
                                               weights=augmentation["A_rot1"]["weights"])
   
            aug_state["A_rot1"] = aug_rotations.clone()
            rot_mat = tls.quat2rot(aug_rotations,device=device)
            aug_mat = torch.matmul(aug_mat,rot_mat)
        
        
     if "A_scale2" in augmentation and augmentation["A_scale2"] is not None:
            aug_scales = create_random_scale_params(
                                       n_samples=n_samples,
                                       dim=dim,
                                       scale_interv=augmentation["A_scale2"])
            
            #scale_mat = bm.diag_mat(aug_scales)
            scale_mat = torch.diag_embed(tls.ext(aug_scales)).to(device=device)
            aug_mat = torch.matmul(aug_mat,scale_mat)    
        
     if "inv_A_rot1_after_a_A_scale2" in augmentation and augmentation["inv_A_rot1_after_a_A_scale2"] is not None and augmentation["inv_A_rot1_after_a_A_scale2"]:
            if dim == 3:
                aug_rotations[:,3] *= -1
                #rot_mat = bm.quat2rot(aug_rotations)
                rot_mat = tls.quat2rot(aug_rotations,device=device)
                aug_mat = torch.matmul(aug_mat,rot_mat)
            else:
                aug_rotations *= -1
                rot_mat = tls.quat2rot(aug_rotations,device=device)
                #rot_mat = bm.quat2rot(aug_rotations)
                aug_mat = torch.matmul(aug_mat,rot_mat)
        
     if "A_rot2" in augmentation and augmentation["A_rot2"] is not None:
        aug_rotations = create_random_rot_params(
                                           n_samples=n_samples,
                                           dim=dim,
                                           max_angle=augmentation["A_rot2"]["angle"],
                                           weights=augmentation["A_rot2"]["weights"])

        
        if "A_rot2_keep_axis" in augmentation and augmentation["A_rot2_keep_axis"] and  "A_rot2" in aug_state:
            aug_rotations[:,:3] = aug_state["A_rot2"][:,:3]
            
        if "A_rot2_keep_mat" in augmentation and augmentation["A_rot2_keep_mat"] and  "A_rot2" in aug_state:
            aug_rotations = aug_state["A_rot2"].clone()
            
        aug_state["A_rot2"] = aug_rotations.clone()
        #rot_mat = bm.quat2rot(aug_rotations)
        rot_mat = tls.quat2rot(aug_rotations,device=device)
        aug_mat = torch.matmul(aug_mat,rot_mat)

     if "A_shift" in augmentation and augmentation["A_shift"] is not None:
        aug_shifts = create_random_translation_params(
                                   n_samples=n_samples,
                                   dim=dim,
                                   offset_interv=augmentation["A_shift"])
        
        shift_mat = torch.eye(dim+1).unsqueeze(0).repeat([n_samples,1,1]).to(device=device)
        shift_mat[:,-1,:dim] = aug_shifts
        #scale_mat = torch.diag_embed(tls.ext(aug_scales)).to(device=device)
        aug_mat = torch.matmul(aug_mat,shift_mat)    
       
         
     if "A_post" in augmentation and augmentation["A_post"] is not None:
         aug_mat = torch.matmul(aug_mat,augmentation["A_post"].to(device)) 
         
     aug_state["aug_mat"] = aug_mat
     return aug_mat,aug_state
         
         
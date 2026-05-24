import torch
from torch import nn, optim 
dtype = torch.cuda.FloatTensor
import numpy as np 
import matplotlib.pyplot as plt 
import scipy.io

from skimage.metrics import peak_signal_noise_ratio
from PIL import Image

from load_data import load_dataset
from Model import NeurSTT
from SVTV import SVTV3D

from PSNR import psnr
from SSIM import ssim
from PSNR import psnr_video
from SSIM import ssim_video

from FSIM_video import fsim_video
import time 

w_decay = 1
lr_real = 0.0003
max_iter =  6001
down = [1.9,1.9,1,1]
omega = 1.2

file = "akiyo_cif.yuv"


width, height = 352, 288
num_frames = 20  
missing_ratio = 0.9
video_np, mask_video_np, mask_np = load_dataset(file, width, height, num_frames, missing_ratio)


video = torch.from_numpy(video_np).type(dtype).cuda().permute(1,2,3,0)
mask_video = torch.from_numpy(mask_video_np).type(dtype).cuda().permute(1,2,3,0)

[n_1,n_2,n_3,n_4] = video.shape

n1_channel = int(n_1) 
n2_channel = int(n_2) 
n4_channel = int(n_4) 

r_1 = int(n_1/down[0]) 
r_2 = int(n_2/down[1])
r_3 = int(n_3/down[2])
r_4 = int(n_4/down[3])

mask = torch.ones(video.shape).type(dtype)
mask[mask_video == 0] = 0 
mask_video[mask == 0] = 0

mid_channel = 300


U_input = torch.from_numpy(np.array(range(1,n_1*3+1))).reshape(1,n_1*3).type(dtype)
V_input = torch.from_numpy(np.array(range(1,n_2*3+1))).reshape(1,n_2*3).type(dtype)
W_input = torch.from_numpy(np.array(range(1,n_4*3+1))).reshape(1,n_4*3).type(dtype)

U_input_tv = torch.from_numpy(np.array(range(1,n_1*3+1))).reshape(1,n_1*3).type(dtype)
V_input_tv = torch.from_numpy(np.array(range(1,n_2*3+1))).reshape(1,n_2*3).type(dtype)
W_input_tv = torch.from_numpy(np.array(range(1,n_4*3+1))).reshape(1,n_4*3).type(dtype)


model = NeurSTT(r_1,r_2,r_3,r_4,mid_channel).type(dtype)

params = [x for x in model.parameters()]
s = sum([np.prod(list(p.size())) for p in params])
# print('Number of params: %d' % s)

T = torch.zeros(n_1, n_2, n_3).type(dtype)
optimizer = optim.Adam(params, lr=lr_real, weight_decay=w_decay)

# phi = 0.000035
phi = 0.0001 
                                                                                            
for iter in range(max_iter):
    outputs = model(U_input, V_input, W_input, U_input_tv, V_input_tv, W_input_tv, omega)
    video_Out, out_tv, dx, dy, dz = (tensor for tensor in outputs)
    loss = torch.norm(video_Out*mask-mask_video*mask,2)
    
    loss  = loss + phi * SVTV3D(video_Out, dx, dy, dz, 1, 1e-6)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    video_recovery = video_Out*(1-mask) + mask_video*mask
    if iter % 100 == 0:
        ps = peak_signal_noise_ratio(np.clip(video.cpu().detach().numpy(),0,1),
                                      video_recovery.cpu().detach().numpy())
        
        sm = ssim(np.clip(video.cpu().detach().numpy(),0,1), video_recovery.cpu().detach().numpy())

        print('iteration:',iter,'PSNR',ps)
        # print('iteration:',iter,'SSIM',sm)
        plt.figure(figsize=(15,45))
        
        show = [0,1,2] 
        plt.subplot(131)
        plt.imshow(np.clip(np.stack((video[:,:,:,2][:,:,show[0]].cpu().detach().numpy(),
                              video[:,:,:,2][:,:,show[1]].cpu().detach().numpy(),
                              video[:,:,:,2][:,:,show[2]].cpu().detach().numpy()),2),0,1))
        plt.title('gt')
    
        plt.subplot(132)
        plt.imshow(np.clip(np.stack((mask_video[:,:,:,2][:,:,show[0]].cpu().detach().numpy(),
                              mask_video[:,:,:,2][:,:,show[1]].cpu().detach().numpy(),
                              mask_video[:,:,:,2][:,:,show[2]].cpu().detach().numpy()),2),0,1))
        plt.title('mask')

        plt.subplot(133)
        plt.imshow(np.clip(np.stack((video_recovery[:,:,:,2][:,:,show[0]].cpu().detach().numpy(),
                              video_recovery[:,:,:,2][:,:,show[1]].cpu().detach().numpy(),
                              video_recovery[:,:,:,2][:,:,show[2]].cpu().detach().numpy()),2),0,1))
        plt.title('out')
        plt.show()


video_np = video.detach().cpu().numpy()
video_mask_np = mask_video.detach().cpu().numpy()
video_recovery_np = video_recovery.detach().cpu().numpy()


psnr_value = psnr(video_np, video_mask_np, 1)
print("PSNR_init: ", psnr_value)

ssim_value = ssim(video_np, video_mask_np)
print("SSIM_init: ", ssim_value)

FSIM, fsim_values = fsim_video(video_np, video_mask_np)
print("FSIM_init: ", FSIM)


psnr_value = psnr(video_np, video_recovery_np, 1)
print("PSNR: ", psnr_value)

ssim_value = ssim(video_np, video_recovery_np)
print("SSIM: ", ssim_value)

FSIM, fsim_values = fsim_video(video_np, video_recovery_np)
print("FSIM: ", FSIM)



psnr_list = psnr_video(video_np, video_recovery_np, 1)
max_idx = psnr_list.index(max(psnr_list))
psnr_value = float(np.mean(psnr_list))
print("max_idx: ", max_idx )
print("psnr_value: ", psnr_value )

ssim_list = ssim_video(video_np, video_recovery_np)
max_idx = ssim_list.index(max(ssim_list))
ssim_value = float(np.mean(ssim_list))
print("max_idx: ", max_idx )
print("ssim_value: ", ssim_value)


# k= max_idx
# plt.figure(figsize=(5, 5))
# plt.imshow(video[:,:,:,k].cpu().detach().numpy())
# plt.axis('off')
# plt.savefig('akiyo_0.1.png', dpi=500, bbox_inches='tight', pad_inches=0) 

# plt.figure(figsize=(5, 5))
# plt.imshow(mask_video[:,:,:,k].cpu().detach().numpy())
# plt.axis('off')
# plt.savefig('akiyo_0.1_mask.png', dpi=500, bbox_inches='tight', pad_inches=0) 
    
# plt.figure(figsize=(5, 5))
# plt.imshow(video_recovery[:,:,:,k].cpu().detach().numpy())
# plt.axis('off')
# plt.savefig('akiyo_0.1_recovery.png', dpi=500, bbox_inches='tight', pad_inches=0) 
    
# from scipy.io import savemat

# savemat('akiyo_0.1.mat', {'video': video_np})
# savemat('akiyo_0.1_mask.mat', {'video_mask': video_mask_np})
# savemat('akiyo_0.1_recovery.mat', {'video_recovery': video_recovery_np})




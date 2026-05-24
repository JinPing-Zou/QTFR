
# # file = "bridge-close_cif.yuv"


# import numpy as np
# import torch
# import piq

# def compute_metrics(video_gt, video_rec, missing_indices):
#     if video_gt.max() > 1.0 or video_gt.min() < 0.0:
#         video_gt = np.clip(video_gt, 0.0, 1.0)
#     if video_rec.max() > 1.0 or video_rec.min() < 0.0:
#         video_rec = np.clip(video_rec, 0.0, 1.0) 
    
#     psnr_values = []
#     ssim_values = []
#     fsim_values = []

#     for idx in missing_indices:

#         gt_frame = video_gt[:, :, :, idx]  
#         rec_frame = video_rec[:, :, :, idx] 
        
#         psnr_value = psnr(gt_frame, rec_frame,1)
#         psnr_values.append(psnr_value)

#         ssim_value = ssim(gt_frame, rec_frame)
#         ssim_values.append(ssim_value)

#         gt_frame_tensor = torch.from_numpy(gt_frame).unsqueeze(0).permute(0, 3, 1, 2).float()
#         rec_frame_tensor = torch.from_numpy(rec_frame).unsqueeze(0).permute(0, 3, 1, 2).float()
#         fsim_loss_value = piq.FSIMLoss(data_range=1.0)(gt_frame_tensor, rec_frame_tensor).item()
#         fsim_value = 1 - fsim_loss_value
#         fsim_values.append(fsim_value)

#     return psnr_values, ssim_values, fsim_values

# missing_indices = list(np.where(mask_np == 0)[0])
# # psnr_values, ssim_values, fsim_values = compute_metrics(video_np, video_mask_np, missing_indices)
# psnr_values, ssim_values, fsim_values = compute_metrics(video_np, video_recovery_np, missing_indices)
# psnr_mean= np.mean(psnr_values)
# ssim_mean= np.mean(ssim_values)
# fsim_mean= np.mean(fsim_values)

# print(missing_indices)

# print(f"PSNR values: {psnr_values}")
# print(f"SSIM values: {ssim_values}")
# print(f"FSIM values: {fsim_values}")

# print(f"PSNR mean: {psnr_mean}")
# print(f"SSIM mean: {ssim_mean}")
# print(f"FSIM mean: {fsim_mean}")


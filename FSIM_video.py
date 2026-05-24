
import numpy as np
import torch
import piq

import numpy as np
import torch
import piq

def fsim_video(video_gt, video_rec):
    """
    video_gt, video_rec: numpy array, shape (H, W, C, T)
    return: average FSIM over all frames
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    H, W, C, T = video_gt.shape
    fsim_values = []

    for t in range(T):
        img1 = video_gt[:, :, :, t]
        img2 = video_rec[:, :, :, t]

        img1 = img1.astype(np.float32)
        img2 = img2.astype(np.float32)

        # GT
        if video_gt.dtype == np.uint8:
            img1 = img1 / 255.0
        else:
            img1 = np.clip(img1, 0.0, 1.0)

        # REC
        if video_rec.dtype == np.uint8:
            img2 = img2 / 255.0
        else:
            img2 = np.clip(img2, 0.0, 1.0)

        x = torch.from_numpy(img1).permute(2, 0, 1).unsqueeze(0).to(device)
        y = torch.from_numpy(img2).permute(2, 0, 1).unsqueeze(0).to(device)

        x = x.clamp(0.0, 1.0)
        y = y.clamp(0.0, 1.0)

        fsim_val = piq.fsim(x, y, data_range=1.0, reduction='mean').item()
        fsim_values.append(fsim_val)

    return float(np.mean(fsim_values)), fsim_values



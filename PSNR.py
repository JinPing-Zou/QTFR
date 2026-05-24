import numpy as np

def psnr(img1, img2, peakval):
    if img1.shape != img2.shape:
        raise ValueError("Input images must have the same dimensions.")
    
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 10 * np.log10((peakval ** 2) / mse)
    return psnr


def psnr_video(video1, video2, peakval=1.0):

    if video1.shape != video2.shape:
        raise ValueError("Input videos must have the same dimensions.")

    _, _, _, T = video1.shape
    
    psnr_list = []
    for t in range(T):
        frame1 = video1[:, :, :, t]
        frame2 = video2[:, :, :, t]
        psnr_list.append(psnr(frame1, frame2, peakval))
    
    return psnr_list



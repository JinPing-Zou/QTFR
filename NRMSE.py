import numpy as np

def nrmse(img1, img2):

    assert img1.shape == img2.shape, "两张图像尺寸不一致"
    assert img1.ndim == 3 and img1.shape[2] == 3, "输入必须是RGB图像"
    
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    rmse_channels = []
    for c in range(3):
        diff = img1[..., c] - img2[..., c]
        mse = np.mean(diff**2)
        rmse = np.sqrt(mse)
        rmse_channels.append(rmse)
    
    nrmse = np.mean([rmse for rmse in rmse_channels])
    return nrmse


# if __name__ == "__main__":

#     img1 = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)/256
#     img2 = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)/256
    

#     nrmse_value = compute_nrmse(img1, img2)
#     print(f"NRMSE: {nrmse_value:.4f}")


import numpy as np 
import cv2

def read_yuv(filename, width, height, frame_idx):
    with open(filename, 'rb') as f:
        frame_size = width * height * 3 // 2
        f.seek(frame_size * frame_idx)
        y = np.frombuffer(f.read(width*height), dtype=np.uint8).reshape((height, width))
        u = np.frombuffer(f.read(width*height//4), dtype=np.uint8).reshape((height//2, width//2))
        v = np.frombuffer(f.read(width*height//4), dtype=np.uint8).reshape((height//2, width//2))
        u_up = cv2.resize(u, (width, height), interpolation=cv2.INTER_LINEAR)
        v_up = cv2.resize(v, (width, height), interpolation=cv2.INTER_LINEAR)
        yuv = cv2.merge([y, u_up, v_up])
        rgb = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
        return rgb


# random
def load_dataset(file, width, height, num_frames, missing_ratio=0.5):
    X = []
    Y = []
    np.random.seed(5)  
    for i in range(num_frames):
        frame = read_yuv(file, width, height, i)
        mask2d = np.random.choice([0,1], size=frame.shape[:2], p=[missing_ratio, 1-missing_ratio])
        mask = np.repeat(mask2d[:, :, np.newaxis], 3, axis=2)
        corrupted = frame * mask
        X.append(corrupted / 255.0)
        Y.append(frame / 255.0)
    mask_video = np.array(X)
    video = np.array(Y)
    return video, mask_video, mask


# # tube
# def load_dataset(file, width, height, num_frames, missing_ratio=0.5):
#     X = []
#     Y = []
#     np.random.seed(5)
#     example_frame = read_yuv(file, width, height, 0)
#     mask2d = np.random.choice([0,1], size=example_frame.shape[:2], p=[missing_ratio, 1-missing_ratio])
#     mask = np.repeat(mask2d[:, :, np.newaxis], 3, axis=2)
#     # mask = np.random.choice([0,1], size=example_frame.shape, p=[missing_ratio, 1-missing_ratio]) 
#     for i in range(num_frames):
#         frame = read_yuv(file, width, height, i)
#         corrupted = frame * mask
#         X.append(corrupted / 255.0)
#         Y.append(frame / 255.0)
#     mask_video = np.array(X)
#     video = np.array(Y)
#     return video, mask_video, mask


# # slice
# def load_dataset(file, width, height, num_frames, missing_ratio=0.2):
#     X = []
#     Y = []
#     np.random.seed(5) 
#     num_missing = int(num_frames * missing_ratio)  
#     frame_mask_flags = np.ones(num_frames, dtype=int)
    
#     missing_indices = np.random.choice(num_frames, size=num_missing, replace=False)
#     frame_mask_flags[missing_indices] = 0

#     for i in range(num_frames):
#         frame = read_yuv(file, width, height, i)
#         if frame_mask_flags[i] == 0:
#             corrupted = np.zeros_like(frame)
#         else:
#             corrupted = frame.copy()
        
#         X.append(corrupted / 255.0)
#         Y.append(frame / 255.0)
    
#     mask_video = np.array(X)
#     video = np.array(Y)
#     return video, mask_video, frame_mask_flags

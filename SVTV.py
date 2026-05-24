import torch


def STV3D(video, dx, dy, dz, eps):
    H, W, C, T = video.shape
    assert C == 3

    DX = dx   
    DY = dy  
    DT = dz   

    Q = torch.tensor([[ 2., -1., -1.],
                      [-1.,  2., -1.],
                      [-1., -1.,  2.]],
                      device=video.device, dtype=video.dtype)

    VX = torch.tensordot(DX, Q, dims=([2],[1]))  
    VY = torch.tensordot(DY, Q, dims=([2],[1]))  
    VT = torch.tensordot(DT, Q, dims=([2],[1]))  

    cs_x = (VX.pow(2).sum(dim=-1).clamp_min(eps).sqrt()) / 3.0   
    cs_y = (VY.pow(2).sum(dim=-1).clamp_min(eps).sqrt()) / 3.0   
    cs_t = (VT.pow(2).sum(dim=-1).clamp_min(eps).sqrt()) / 3.0 

    STV_vox = torch.sqrt(cs_x**2 + cs_y**2 + cs_t**2)
    
    # STV_vox = torch.norm(cs_xi,1) + torch.norm(cs_yi,1) + lambda_t * torch.norm(cs_ti,1)
    return STV_vox.sum()


def VTV3D(video, dx, dy, dz, eps):

    DX = dx   
    DY = dy  
    DT = dz 

    DXc = torch.norm(DX, dim=2)       
    DYc = torch.norm(DY, dim=2)      
    DTc = torch.norm(DT, dim=2)        

    grad_mag = torch.sqrt(DXc**2 + DYc**2 + DTc**2 + eps)
    # grad_mag = torch.norm(DXc,1) + torch.norm(DYc,1) + lambda_t * torch.norm(DTc,1)
    return grad_mag.sum()       

def SVTV3D(video, dx, dy, dz, alpha, eps=1e-6):
    return alpha * STV3D(video, dx, dy, dz, eps=eps) +  VTV3D(video, dx, dy, dz, eps=eps)

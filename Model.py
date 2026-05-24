import torch
from torch import nn, optim 
dtype = torch.cuda.FloatTensor
import math

n1_channel = int(288) 
n2_channel = int(352) 
n4_channel = int(20) 

class NeurSTT(nn.Module):
    def __init__(self, r_1, r_2, r_3, r_4, mid_channel):
        super(NeurSTT, self).__init__()
        self.centre = nn.Parameter(torch.Tensor(r_1,r_2,r_3,r_4).type(dtype))
        self.U_net1 = nn.Parameter(torch.Tensor(n1_channel*3,1).type(dtype))
        self.U_net2 = nn.Parameter(torch.Tensor(n1_channel*3, n1_channel*3).type(dtype))
        self.U_net3 = nn.Parameter(torch.Tensor(r_1,n1_channel*3).type(dtype))
        self.V_net1 = nn.Parameter(torch.Tensor(n2_channel*3, 1).type(dtype))
        self.V_net2 = nn.Parameter(torch.Tensor(n2_channel*3, n2_channel*3).type(dtype))
        self.V_net3 = nn.Parameter(torch.Tensor(r_2, n2_channel*3).type(dtype))
        self.W_net1 = nn.Parameter(torch.Tensor(n4_channel*3, 1).type(dtype))
        self.W_net2 = nn.Parameter(torch.Tensor(n4_channel*3, n4_channel*3).type(dtype))
        self.W_net3 = nn.Parameter(torch.Tensor(r_4, n4_channel*3).type(dtype))
        self.init_weights()

    def init_weights(self):
        stdv = 1 / math.sqrt(self.centre.size(0))
        self.centre.data.uniform_(-stdv, stdv)
        std = 5
        for net in [self.U_net1, self.U_net2, self.U_net3, self.V_net1, self.V_net2, self.V_net3, self.W_net1, self.W_net2, self.W_net3]:
            nn.init.kaiming_normal_(net, a=math.sqrt(std))

    def forward(self, U_input, V_input, W_input, U_input_tv, V_input_tv, W_input_tv, omega):
        U = self.U_net3 @ torch.sin(omega * self.U_net2 @ torch.sin(omega * self.U_net1 @ U_input))  # r_1 n_1
        V = self.V_net3 @ torch.sin(omega * self.V_net2 @ torch.sin(omega * self.V_net1 @ V_input))  # r_2 n_2
        W = self.W_net3 @ torch.sin(omega * self.W_net2 @ torch.sin(omega * self.W_net1 @ W_input))  # r_3 n_3

        U_tv = self.U_net3 @ torch.sin(omega * self.U_net2 @ torch.sin(omega * self.U_net1 @ U_input_tv))  # r_1 n_1
        V_tv = self.V_net3 @ torch.sin(omega * self.V_net2 @ torch.sin(omega * self.V_net1 @ V_input_tv))  # r_2 n_2
        W_tv = self.W_net3 @ torch.sin(omega * self.W_net2 @ torch.sin(omega * self.W_net1 @ W_input_tv))  # r_3 n_3

        out = self.centre
        U = reshape_UVW(U.T)
        
        V = reshape_UVW(V.T)

        W = reshape_UVW(W.T)
        
        out = QU_hamilton_product(U, out)
        out = QV_hamilton_product(V, out)
        out = QW_hamilton_product(W, out)
        out = out.permute(0,1,3,2)[:, :, 1:, :]
        # print("out after W multiplication:", out.shape) 
        
        out_tv = self.centre
        U_tv = reshape_UVW(U_tv.T)
        # print("U matrix:", U.shape)
        V_tv = reshape_UVW(V_tv.T)
        W_tv = reshape_UVW(W_tv.T)
        
        out_tv = QU_hamilton_product(U_tv, out_tv)
        out_tv = QV_hamilton_product(V_tv, out_tv)
        out_tv = QW_hamilton_product(W_tv, out_tv)
        out_tv = out_tv.permute(0,1,3,2)[:, :, 1:, :]
        # print(" out_tv multiplication:", out_tv.shape)


        dx_leaf = self.U_net3 @ (
                    omega * torch.cos(omega * self.U_net2 @ torch.sin(omega * self.U_net1 @ U_input_tv)) * (
                        self.U_net2 @ (
                        omega * self.U_net1.repeat(1, U_input_tv.shape[1]) * torch.cos(
                    omega * self.U_net1 @ U_input_tv))))
        dy_leaf = self.V_net3 @ (
                    omega * torch.cos(omega * self.V_net2 @ torch.sin(omega * self.V_net1 @ V_input_tv)) * (
                        self.V_net2 @ (
                        omega * self.V_net1.repeat(1, V_input_tv.shape[1]) * torch.cos(
                    omega * self.V_net1 @ V_input_tv))))
        dz_leaf = self.W_net3 @ (
                    omega * torch.cos(omega * self.W_net2 @ torch.sin(omega * self.W_net1 @ W_input_tv)) * (
                        self.W_net2 @ (
                        omega * self.W_net1.repeat(1, W_input_tv.shape[1]) * torch.cos(
                    omega * self.W_net1 @ W_input_tv))))
        

        dx_leaf = reshape_UVW(dx_leaf.T)
        dx = self.centre
        dx = QU_hamilton_product(dx_leaf, dx)
        dx = QV_hamilton_product(V_tv, dx)
        dx = QW_hamilton_product(W_tv, dx)
        dx = dx.permute(0,1,3,2)[:, :, 1:, :]
        # print(" dx multiplication:", dx.shape)
        
        dy_leaf = reshape_UVW(dy_leaf.T)
        dy = self.centre
        dy = QU_hamilton_product(U_tv, dy)
        dy = QV_hamilton_product(dy_leaf, dy)
        dy = QW_hamilton_product(W_tv, dy)
        dy = dy.permute(0,1,3,2)[:, :, 1:, :]
        # print(" dy multiplication:", dy.shape)
        
        dz_leaf = reshape_UVW(dz_leaf.T)
        dz = self.centre
        dz = QU_hamilton_product(U_tv, dz)
        dz = QV_hamilton_product(V_tv, dz)
        dz = QW_hamilton_product(dz_leaf, dz)
        dz = dz.permute(0,1,3,2)[:, :, 1:, :]
        # print(" dz multiplication:", dz.shape)
        
        return out, out_tv, dx, dy, dz
    
    
def reshape_UVW(tensor):
    if tensor.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {tensor.shape}")

    n1, n2 = tensor.shape
    if n1 % 3 != 0:
        raise ValueError(f"n1={n1} is not divisible by 3")
    return tensor.reshape(n1// 3, n2, 3)

def quaternion_multiply(r1_t, i1_t, j1_t, k1_t, r2, i2, j2, k2):
    r = r2 @ r1_t - i2 @ i1_t - j2 @ j1_t - k2 @ k1_t
    i = i2 @ r1_t + r2 @ i1_t + k2 @ j1_t - j2 @ k1_t
    j = j2 @ r1_t - k2 @ i1_t + r2 @ j1_t + i2 @ k1_t
    k = k2 @ r1_t + j2 @ i1_t - i2 @ j1_t + r2 @ k1_t
    return r, i, j, k

def QU_hamilton_product(X, centre):
    zeros_X = torch.zeros((X.shape[0], X.shape[1], 1), dtype=X.dtype, device=X.device)
    X_padded = torch.cat([zeros_X, X], dim=2) 
    
    zeros_centre = torch.zeros((centre.shape[0], centre.shape[1], 1, centre.shape[3]), 
                               dtype=centre.dtype, device=centre.device)
    centre_padded = torch.cat([zeros_centre, centre], dim=2)  

    r1, i1, j1, k1 = X_padded.unbind(dim=2)  
    r2, i2, j2, k2 = centre_padded.permute(1,2,3,0).unbind(dim=1) 

    r1_t, i1_t, j1_t, k1_t = r1.t(), i1.t(), j1.t(), k1.t()
    
    r, i, j, k = quaternion_multiply(r1_t, i1_t, j1_t, k1_t, r2, i2, j2, k2)
    output = torch.stack((r, i, j, k), dim=-1)
    return output

def QV_hamilton_product(X, centre):
    zeros_X = torch.zeros((X.shape[0], X.shape[1], 1), dtype=X.dtype, device=X.device)
    X_padded = torch.cat([zeros_X, X], dim=2) 

    r1, i1, j1, k1 = X_padded.unbind(dim=2)  
    r2, i2, j2, k2 = centre.permute(2,1,3,0).unbind(dim=2) 

    r1_t, i1_t, j1_t, k1_t = r1.t(), i1.t(), j1.t(), k1.t()
    
    r, i, j, k = quaternion_multiply(r1_t, i1_t, j1_t, k1_t, r2, i2, j2, k2)
    output = torch.stack((r, i, j, k), dim=-1)
    return output

def QW_hamilton_product(X, centre):
    zeros_X = torch.zeros((X.shape[0], X.shape[1], 1), dtype=X.dtype, device=X.device)
    X_padded = torch.cat([zeros_X, X], dim=2) 

    r1, i1, j1, k1 = X_padded.unbind(dim=2)  
    r2, i2, j2, k2 = centre.permute(0,2,3,1).unbind(dim=2) 

    r1_t, i1_t, j1_t, k1_t = r1.t(), i1.t(), j1.t(), k1.t()
    
    r, i, j, k = quaternion_multiply(r1_t, i1_t, j1_t, k1_t, r2, i2, j2, k2)
    output = torch.stack((r, i, j, k), dim=-1)
    return output
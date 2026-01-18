import torch
import torch
import torch
import torch.nn as nn
from neuralop.models.fno import FNO as FNO_lib

class FNO2d(nn.Module):
    """
    Wrapper around neuraloperator.architecture.FNO
    """
    def __init__(self, modes1, modes2, width, in_channels, out_channels):
        super(FNO2d, self).__init__()
        
        # neuraloperator FNO args:
        # n_modes: tuple (modes1, modes2)
        # hidden_channels: width
        # in_channels: input channels
        # out_channels: output channels
        
        self.fno = FNO_lib(
            n_modes=(modes1, modes2),
            hidden_channels=width,
            in_channels=in_channels + 2, # We append grid (x,y)
            out_channels=out_channels
        )

    def forward(self, x):
        # x shape: [batch, x, y, channels]
        # neuraloperator FNO usually expects [batch, channels, x, y] or [batch, x, y, channels] depending on config.
        # But commonly in PyTorch: [Batch, Channel, Height, Width]
        
        # Our dataset provides [batch, x, y, channels]
        # We need to append grid.
        
        grid = self.get_grid(x.shape, x.device) # [batch, x, y, 2]
        x = torch.cat((x, grid), dim=-1) # [batch, x, y, c+2]
        
        # Permute to [batch, channels, x, y] for FNO if it expects standard PyTorch layout
        x = x.permute(0, 3, 1, 2)
        
        out = self.fno(x) # [batch, out_channels, x, y]
        
        # Permute back to [batch, x, y, out_channels] for training target comparison
        out = out.permute(0, 2, 3, 1)
        
        return out

    def get_grid(self, shape, device):
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        return torch.cat((gridx, gridy), dim=-1).to(device)

import numpy as np

import torch
import torch.nn as nn
from torch.nn import BatchNorm2d

class ConditioningNet(nn.Module):
    """
    A lightweight conditioning network (Micro-Encoder) that extracts multi-scale features
    from a reference image.
    Structure: 4 stages matching UNet resolutions (1x, 2x, 4x, 8x).
    """
    def __init__(self, in_channels=3, base_channels=32, num_levels=4):
        super().__init__()
        self.num_levels = num_levels
        self.layers = nn.ModuleList()
        
        # Level 0 (1x): Conv3x3 -> GN -> SiLU
        self.layers.append(nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, base_channels),
            nn.SiLU()
        ))
        
        current_channels = base_channels
        # Levels 1 to 3 (2x, 4x, 8x): Downsample -> Conv3x3 -> GN -> SiLU
        for i in range(1, num_levels):
            out_channels = current_channels * 2
            self.layers.append(nn.Sequential(
                nn.AvgPool2d(2),
                nn.Conv2d(current_channels, out_channels, kernel_size=3, padding=1),
                nn.GroupNorm(4, out_channels), # Small number of groups for small channels
                nn.SiLU()
            ))
            current_channels = out_channels

    def forward(self, x):
        features = []
        h = x
        for layer in self.layers:
            h = layer(h)
            features.append(h)
        return features

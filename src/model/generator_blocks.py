import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, channels, k_r, D_r):
        super().__init__()
        self.steps = nn.ModuleList()

        for dilation_pair in D_r:
            step = nn.ModuleList()
            for dilation in dilation_pair:
                padding = dilation * (k_r - 1) // 2
                step.append(nn.LeakyReLU(0.1))
                step.append(nn.Conv1d(channels, channels, k_r, dilation=dilation, padding=padding))
            self.steps.append(step)

    def forward(self, x):
        for step in self.steps:
            skip = x
            for layer in step:
                x = layer(x)
            x = x + skip
        return x


class MRF(nn.Module):
    def __init__(self, channels, k_r, D_r):
        super().__init__()
        self.branches = nn.ModuleList(
            ResidualBlock(channels, kernel, dilation_pairs)
            for kernel, dilation_pairs in zip(k_r, D_r, strict=True)
        )

    def forward(self, x):
        return torch.stack([branch(x) for branch in self.branches]).sum(dim=0)


class UpsamplingBlock(nn.Module):
    def __init__(self, in_channels, k_u, k_r, D_r):
        super().__init__()
        out_channels = in_channels // 2
        stride = k_u // 2
        padding = (k_u - stride) // 2
        self.activation = nn.LeakyReLU(0.1)
        self.upsample = nn.ConvTranspose1d(in_channels, out_channels, k_u, stride, padding)
        self.mrf = MRF(out_channels, k_r, D_r)

    def forward(self, x):
        return self.mrf(self.upsample(self.activation(x)))

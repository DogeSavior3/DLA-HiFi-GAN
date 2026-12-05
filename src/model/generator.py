import torch
from torch import nn

from src.model.generator_blocks import UpsamplingBlock


class Generator(nn.Module):
    def __init__(self, n_mels, h_u, k_u, k_r, D_r):
        super().__init__()
        self.input_conv = nn.Conv1d(n_mels, h_u, kernel_size=7, padding=3)
        self.upsampling = nn.ModuleList()
        channels = h_u
        for kernel in k_u:
            self.upsampling.append(UpsamplingBlock(channels, kernel, k_r, D_r))
            channels //= 2

        self.output_activation = nn.LeakyReLU(0.1)
        self.output_conv = nn.Conv1d(channels, 1, kernel_size=7, padding=3)

    def forward(self, mel):
        x = self.input_conv(mel)
        for block in self.upsampling:
            x = block(x)
        return torch.tanh(self.output_conv(self.output_activation(x)))

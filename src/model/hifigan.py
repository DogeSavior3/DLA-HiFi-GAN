from torch import nn

from src.model.discriminator import MultiPeriodDiscriminator, MultiScaleDiscriminator
from src.model.generator import Generator


class HiFiGAN(nn.Module):
    def __init__(self, n_mels, h_u, k_u, k_r, D_r, msd, mpd):
        super().__init__()
        self.generator = Generator(n_mels, h_u, k_u, k_r, D_r)
        self.mpd = MultiPeriodDiscriminator(**mpd)
        self.msd = MultiScaleDiscriminator(**msd)

    def forward(self, mel):
        return self.generator(mel)

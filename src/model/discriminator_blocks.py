from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm, weight_norm


class PeriodDiscriminator(nn.Module):
    def __init__(
        self, period, in_channels, channels, kernel_size,
        strides, score_kernel_size, norm = "",
    ):
        super().__init__()
        self.period = period
        normalize = {
            "": nn.Identity(),
            "weight_norm": weight_norm,
            "spectral_norm": spectral_norm,
        }[norm]
        self.convs = nn.ModuleList()

        kernel = (kernel_size, 1)
        padding = (kernel_size // 2, 0)
        for out_channels, stride in zip(channels, strides, strict=True):
            conv = nn.Conv2d(in_channels, out_channels, kernel, (stride, 1), padding)
            self.convs.append(normalize(conv))
            in_channels = out_channels

        self.activation = nn.LeakyReLU(0.1)
        score_kernel = (score_kernel_size, 1)
        score_padding = (score_kernel_size // 2, 0)
        self.score = normalize(nn.Conv2d(in_channels, 1, score_kernel, padding=score_padding))

    def _pad_and_reshape(self, audio):
        batch, channels, length = audio.shape
        pad_right = (-length) % self.period
        if pad_right:
            audio = F.pad(audio, (0, pad_right), mode="reflect")
        return audio.reshape(batch, channels, (length + pad_right) // self.period, self.period)

    def forward(self, audio):
        x = self._pad_and_reshape(audio)
        features = []

        for conv in self.convs:
            x = self.activation(conv(x))
            features.append(x)

        scores = self.score(x)
        features.append(scores)
        return scores.flatten(1), features


class ScaleDiscriminator(nn.Module):
    def __init__(self, in_channels, layers, score_kernel_size, norm = ""):
        super().__init__()
        normalize = {
            "": nn.Identity(),
            "weight_norm": weight_norm,
            "spectral_norm": spectral_norm,
        }[norm]
        self.convs = nn.ModuleList()

        for layer in layers:
            padding = layer["kernel_size"] // 2
            conv = nn.Conv1d(in_channels, padding=padding, **layer)
            self.convs.append(normalize(conv))
            in_channels = layer["out_channels"]

        self.activation = nn.LeakyReLU(0.1)
        padding = score_kernel_size // 2
        self.score = normalize(nn.Conv1d(in_channels, 1, score_kernel_size, padding=padding))

    def forward(self, audio):
        features = []
        x = audio
        for conv in self.convs:
            x = self.activation(conv(x))
            features.append(x)

        scores = self.score(x)
        features.append(scores)
        return scores.flatten(1), features

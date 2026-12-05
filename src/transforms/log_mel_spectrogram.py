import torch
from torch import nn
from torch.nn import functional as F
from torchaudio.transforms import MelSpectrogram


class LogMelSpectrogram(nn.Module):
    def __init__(
        self,
        sample_rate: int = 22050,
        n_fft: int = 1024,
        win_length: int = 1024,
        hop_length: int = 256,
        n_mels: int = 80,
        f_min: float = 0.0,
        f_max: float | None = 8000.0,
        power: float = 1.0,
        center: bool = False,
        pad_mode: str = "reflect",
        mel_scale: str = "slaney",
        norm: str | None = "slaney",
        log_floor: float = 1e-5,
    ) -> None:
        super().__init__()
        self.log_floor = log_floor
        self.pad_size = 0 if center else (n_fft - hop_length) // 2
        self.pad_mode = pad_mode
        self.mel = MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            power=power,
            center=center,
            pad_mode=pad_mode,
            mel_scale=mel_scale,
            norm=norm,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if self.pad_size:
            shape = waveform.shape
            waveform = F.pad(
                waveform.reshape(-1, shape[-1]),
                (self.pad_size, self.pad_size),
                mode=self.pad_mode,
            ).reshape(*shape[:-1], -1)
        return self.mel(waveform).clamp_min(self.log_floor).log()

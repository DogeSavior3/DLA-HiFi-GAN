import torch
from torchaudio.transforms import Resample
from utmos_pytorch import UTMOSScoreTorch


class UTMOS:
    def __init__(self, sample_rate, num_samples=4):
        self.num_samples = num_samples
        self.resample = Resample(sample_rate, 16000)
        self.predictor = None

    @torch.inference_mode()
    def __call__(self, waveform):
        if self.predictor is None:
            self.predictor = UTMOSScoreTorch(device="cpu")
        waveform = self.resample(waveform.detach().cpu())
        return self.predictor.score(waveform).item()

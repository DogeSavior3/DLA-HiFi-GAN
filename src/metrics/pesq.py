from pesq import NoUtterancesError
from torchaudio.transforms import Resample
from torchmetrics.audio.pesq import PerceptualEvaluationSpeechQuality

from src.metrics.base_metric import BaseMetric


class PESQ(BaseMetric):
    def __init__(self, sample_rate, fs, mode, n_processes=1, *, name="PESQ"):
        super().__init__(name=name)
        self.metric = PerceptualEvaluationSpeechQuality(
            fs=fs, mode=mode, n_processes=n_processes
        )
        self.resample = Resample(sample_rate, fs)

    def __call__(self, reconstructed, targets, audio_len, **kwargs):
        scores = []
        for prediction, target, length in zip(
            reconstructed, targets, audio_len, strict=True
        ):
            length = int(length)
            prediction = prediction.reshape(-1)[:length].detach()
            target = target.reshape(-1)[:length].detach()
            prediction = self.resample(prediction.cpu())
            target = self.resample(target.cpu())
            try:
                scores.append(self.metric(prediction, target).item())
            except NoUtterancesError:
                continue
        if not scores:
            return None, 0
        return sum(scores) / len(scores), len(scores)

from torchmetrics.audio.stoi import ShortTimeObjectiveIntelligibility

from src.metrics.base_metric import BaseMetric


class STOI(BaseMetric):
    def __init__(self, fs, extended=False, *, name="STOI"):
        super().__init__(name=name)
        self.metric = ShortTimeObjectiveIntelligibility(fs, extended)

    def __call__(self, reconstructed, targets, audio_len, **kwargs):
        scores = []
        for prediction, target, length in zip(
            reconstructed, targets, audio_len, strict=True
        ):
            length = int(length)
            prediction = prediction.reshape(-1)[:length].detach()
            target = target.reshape(-1)[:length].detach()
            scores.append(self.metric(prediction, target).item())
        return sum(scores) / len(scores)

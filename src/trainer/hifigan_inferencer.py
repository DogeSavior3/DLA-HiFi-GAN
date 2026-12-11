import torch


class HiFiGANInferencer:
    def __init__(self, *, model, device):
        self.model = model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, mel):
        return self.model(mel.to(self.device))

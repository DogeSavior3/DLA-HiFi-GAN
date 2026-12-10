from pathlib import Path

import soundfile as sf
import torch
from torch.nn.functional import pad
from tqdm.auto import tqdm


class HiFiGANInferencer:
    def __init__(self, *, model, mel_transform, device, save_path):
        self.model = model.to(device)
        self.mel_transform = mel_transform.to(device)
        self.device = device
        self.save_path = Path(save_path)
        self.sample_rate = mel_transform.mel.sample_rate
        self.hop_length = mel_transform.mel.hop_length

    @torch.inference_mode()
    def run_inference(self, dataloader):
        self.model.eval()
        self.mel_transform.eval()
        self.save_path.mkdir(parents=True, exist_ok=True)

        for batch in tqdm(dataloader, desc="Reconstructing audio"):
            self.process_batch(batch)

    def process_batch(self, batch):
        audio = batch["audio"].to(self.device)

        for utterance_id, waveform, length in zip(
            batch["id"], audio, batch["audio_len"].tolist(), strict=True
        ):
            reconstructed = self._reconstruct_waveform(waveform[:length])
            sf.write(
                self.save_path / f"{utterance_id}.wav",
                reconstructed.float().cpu().numpy(),
                self.sample_rate,
                subtype="FLOAT",
            )

    def _reconstruct_waveform(self, waveform):
        length = waveform.numel()
        waveform = pad(waveform, (0, (-length) % self.hop_length))
        mel = self.mel_transform(waveform.unsqueeze(0))
        return self.model(mel)[0, 0, :length]

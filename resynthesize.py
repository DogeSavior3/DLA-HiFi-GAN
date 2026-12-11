import argparse
from pathlib import Path

import soundfile as sf
import torch
from omegaconf import OmegaConf
from torch.nn.functional import pad
from tqdm.auto import tqdm

from src.trainer.hifigan_inferencer import HiFiGANInferencer
from src.transforms.log_mel_spectrogram import LogMelSpectrogram
from src.utils.io_audio import load_audio
from src.utils.synthesis import SYNTHESIS_CONFIG, load_vocoder


def audio_batches(audio_dir, sample_rate):
    paths = sorted(Path(audio_dir).glob("*.wav"))
    if not paths:
        raise ValueError(f"No WAV files found in {audio_dir}")

    for path in paths:
        waveform, _ = load_audio(path, target_sr=sample_rate)
        yield {
            "id": [path.stem],
            "audio": waveform.unsqueeze(0),
            "audio_len": torch.tensor([waveform.numel()]),
        }


@torch.inference_mode()
def resynthesize(batches, inferencer, mel_transform, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mel_transform = mel_transform.to(inferencer.device).eval()
    sample_rate = mel_transform.mel.sample_rate
    hop_length = mel_transform.mel.hop_length

    for batch in tqdm(batches, desc="Reconstructing audio"):
        for utterance_id, audio, length in zip(
            batch["id"], batch["audio"], batch["audio_len"].tolist(), strict=True
        ):
            audio = audio[:length].to(inferencer.device)
            audio = pad(audio, (0, (-length) % hop_length))
            mel = mel_transform(audio.unsqueeze(0))
            waveform = inferencer(mel)[0, 0, :length].float().cpu()
            sf.write(
                output_dir / f"{utterance_id}.wav",
                waveform.numpy(),
                sample_rate,
                subtype="FLOAT",
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_dir", type=Path)
    parser.add_argument("--config", type=Path, default=SYNTHESIS_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    vocoder, device = load_vocoder(config)
    inferencer = HiFiGANInferencer(model=vocoder, device=device)
    mel_transform = LogMelSpectrogram()
    resynthesize(
        audio_batches(args.audio_dir, mel_transform.mel.sample_rate),
        inferencer,
        mel_transform,
        args.output_dir or config.resynthesized_path,
    )


if __name__ == "__main__":
    main()

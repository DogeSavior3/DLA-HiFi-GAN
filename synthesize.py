import argparse
from pathlib import Path

import soundfile as sf
import torch
from omegaconf import OmegaConf
from tqdm.auto import tqdm

from src.datasets import CustomDirDataset
from src.trainer.hifigan_inferencer import HiFiGANInferencer
from src.transforms.log_mel_spectrogram import LogMelSpectrogram
from src.utils.synthesis import SYNTHESIS_CONFIG, load_vocoder


@torch.inference_mode()
def synthesize(utterances, acoustic_model, inferencer, output_dir, *, save_mel=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mel_transform = LogMelSpectrogram()
    sample_rate = mel_transform.mel.sample_rate
    log_guard = acoustic_model.cfg.preprocessor.log_zero_guard_value

    for item in tqdm(utterances, desc="Synthesizing speech"):
        tokens = acoustic_model.parse(item["text"]).to(inferencer.device)
        mel = acoustic_model.generate_spectrogram(tokens=tokens).float()
        mel = (mel.exp() - log_guard).clamp_min(mel_transform.log_floor).log()
        waveform = inferencer(mel)[0, 0].float().cpu()

        sf.write(
            output_dir / f"{item['id']}.wav",
            waveform.numpy(),
            sample_rate,
            subtype="FLOAT",
        )
        if save_mel:
            torch.save(mel[0].cpu().clone(), output_dir / f"{item['id']}.pt")


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("data_dir", nargs="?", type=Path)
    source.add_argument("--text")
    parser.add_argument("--config", type=Path, default=SYNTHESIS_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--save-mel", action="store_true")
    args = parser.parse_args()

    if args.text is None:
        utterances = CustomDirDataset(args.data_dir)
    else:
        text = args.text.strip()
        if not text:
            parser.error("--text must not be empty")
        utterances = [{"id": "prompt", "text": text}]

    from nemo.collections.tts.models import FastPitchModel

    config = OmegaConf.load(args.config)
    vocoder, device = load_vocoder(config)
    acoustic_model = FastPitchModel.from_pretrained(config.acoustic_model).to(device)
    acoustic_model.eval()
    inferencer = HiFiGANInferencer(model=vocoder, device=device)
    synthesize(
        utterances,
        acoustic_model,
        inferencer,
        args.output_dir or config.save_path,
        save_mel=args.save_mel,
    )


if __name__ == "__main__":
    main()

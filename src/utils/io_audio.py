import subprocess
import tempfile
from pathlib import Path

import soundfile as sf
import torch


def load_audio(path, target_sr = 22050):
    try:
        info = sf.info(path)
    except sf.LibsndfileError:
        info = None

    if info is not None and info.samplerate == target_sr and info.channels == 1:
        audio, sr = sf.read(path, dtype="float32")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = f"{tmp}/audio.wav"

            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-ar",
                    str(target_sr),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    wav_path,
                ],
                check=True,
            )

            audio, sr = sf.read(wav_path, dtype="float32")

    return torch.from_numpy(audio), sr

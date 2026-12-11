import argparse
from pathlib import Path

import pandas as pd

from src.metrics.pesq import PESQ
from src.metrics.stoi import STOI
from src.metrics.utmos import UTMOS
from src.utils.io_audio import load_audio

SAMPLE_RATE = 22050


def evaluate(generated_dir, reference_dir=None):
    paths = sorted(Path(generated_dir).glob("*.wav"))
    if not paths:
        raise ValueError(f"No WAV files in {generated_dir}")

    utmos = UTMOS(sample_rate=SAMPLE_RATE)
    if reference_dir is not None:
        reference_dir = Path(reference_dir)
        pesq = PESQ(sample_rate=SAMPLE_RATE, fs=16000, mode="wb")
        stoi = STOI(fs=SAMPLE_RATE)

    rows = []
    for path in paths:
        generated, _ = load_audio(path, target_sr=SAMPLE_RATE)
        row = {"id": path.stem, "UTMOS": utmos(generated)}
        if reference_dir is not None:
            reference_path = reference_dir / path.name
            row.update(PESQ=None, STOI=None)
            if reference_path.is_file():
                reference, _ = load_audio(reference_path, target_sr=SAMPLE_RATE)
                length = min(generated.numel(), reference.numel())
                if length >= SAMPLE_RATE // 4:
                    batch = dict(
                        reconstructed=generated.unsqueeze(0),
                        targets=reference.unsqueeze(0),
                        audio_len=[length],
                    )
                    row["PESQ"], _ = pesq(**batch)
                    row["STOI"] = stoi(**batch)
        rows.append(row)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("generated_dir", type=Path)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()

    scores = evaluate(args.generated_dir, args.reference_dir)
    print(scores.to_string(index=False))
    summary = scores.drop(columns="id").astype(float).agg(["mean", "count"])
    print("\n" + summary.T.to_string())
    if args.csv is not None:
        scores.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()

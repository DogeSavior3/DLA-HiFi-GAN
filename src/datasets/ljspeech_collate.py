import torch
from torch.nn.utils.rnn import pad_sequence


def collate_lj(items):
    audios = [item["audio"] for item in items]
    return {
        "audio": pad_sequence(audios, batch_first=True, padding_value=0.0),
        "audio_len": torch.tensor(
            [audio.numel() for audio in audios], dtype=torch.long
        ),
        "id": [item["id"] for item in items],
        "text": [item["text"] for item in items],
    }

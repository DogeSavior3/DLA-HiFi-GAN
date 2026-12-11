from pathlib import Path

from src.datasets.base_dataset import BaseDataset


class CustomDirDataset(BaseDataset):
    def __init__(self, data_dir):
        transcriptions = Path(data_dir) / "transcriptions"
        index = []

        for path in sorted(transcriptions.glob("*.txt")):
            text = path.read_text(encoding="utf-8-sig").strip()
            if not text:
                raise ValueError(f"Empty transcription: {path}")
            index.append({"path": path, "label": text})

        if not index:
            raise ValueError(f"No .txt transcriptions found in {transcriptions}")

        super().__init__(index=index)

    def __getitem__(self, index):
        record = self._index[index]
        return {"id": record["path"].stem, "text": record["label"]}

import random
from pathlib import Path

from src.datasets.base_dataset import BaseDataset
from src.utils.io_audio import load_audio


class LJDataset(BaseDataset):
    def __init__(
        self,
        data_dir,
        split="train",
        index=None,
        limit=None,
        shuffle_index=False,
        val_size=100,
        split_seed=42,
    ):
        self.data_dir = Path(data_dir)
        self.split = split

        if index is None:
            index = self._create_index()

        # Validate the full index so duplicate IDs cannot cross splits.
        super().__init__(index=index)
        split_index = self._select_split(val_size, split_seed)
        self._index = self._shuffle_and_limit_index(split_index, limit, shuffle_index)

    def __getitem__(self, ind):
        record = self._index[ind]
        audio, _ = load_audio(record["path"])
        return {
            "audio": audio,
            "id": record["id"],
            "text": record["label"],
        }

    def _create_index(self):
        index = []
        metadata_path = self.data_dir / "metadata.csv"

        with metadata_path.open(encoding="utf-8") as metadata:
            for line_number, line in enumerate(metadata, start=1):
                fields = line.rstrip("\r\n").split("|")
                if len(fields) != 3 or not fields[0].strip():
                    raise ValueError(f"{metadata_path}:{line_number}: invalid record")

                utterance_id, text, normalized_text = fields
                index.append(
                    {
                        "id": utterance_id,
                        "path": str(self.data_dir / "wavs" / f"{utterance_id}.wav"),
                        "label": normalized_text.strip() or text.strip(),
                    }
                )

        return index

    def _assert_index_is_valid(self, index):
        super()._assert_index_is_valid(index)
        if not index:
            raise ValueError("LJSpeech index is empty")

        seen_ids = set()
        for record in index:
            utterance_id = record.get("id")
            if not isinstance(utterance_id, str) or not utterance_id.strip():
                raise ValueError(f"Missing utterance ID for {record['path']}")
            if utterance_id in seen_ids:
                raise ValueError(f"Duplicate LJSpeech ID: {utterance_id}")
            if not Path(record["path"]).is_file():
                raise FileNotFoundError(record["path"])
            seen_ids.add(utterance_id)

    def _select_split(self, val_size, split_seed):
        if self.split is None:
            return list(self._index)

        index = sorted(self._index, key=lambda record: record["id"])
        random.Random(split_seed).shuffle(index)
        return index[:val_size] if self.split == "val" else index[val_size:]

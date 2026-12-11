import hydra
import torch
from hydra.utils import instantiate, to_absolute_path

from resynthesize import resynthesize
from src.datasets.data_utils import get_dataloaders
from src.utils.init_utils import set_random_seed


@hydra.main(version_base=None, config_path="src/configs", config_name="ljspeech_inference")
def main(config):
    set_random_seed(config.inferencer.seed)

    device = config.inferencer.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    dataloaders, _ = get_dataloaders(config, device)
    model = instantiate(config.model).to(device)
    checkpoint_path = (
        to_absolute_path(config.inferencer.from_pretrained)
        if config.inferencer.from_pretrained
        else instantiate(config.checkpoint)
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint.get("state_dict", checkpoint))
    del checkpoint

    inferencer = instantiate(
        config.inferencer_impl,
        model=model,
        device=device,
    )
    resynthesize(
        dataloaders["val"],
        inferencer,
        instantiate(config.mel_transform),
        to_absolute_path(config.inferencer.save_path),
    )


if __name__ == "__main__":
    main()

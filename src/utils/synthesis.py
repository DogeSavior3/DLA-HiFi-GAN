import torch
from omegaconf import OmegaConf

from src.model.hifigan import HiFiGAN
from src.utils.io_utils import ROOT_PATH

SYNTHESIS_CONFIG = ROOT_PATH / "src/configs/synthesize.yaml"


def load_vocoder(config):
    device = config.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model_config = OmegaConf.to_container(
        OmegaConf.load(ROOT_PATH / "src/configs/model/hifigan.yaml"), resolve=True
    )
    model_config.pop("_target_")
    model = HiFiGAN(**model_config)
    checkpoint = torch.load(
        ROOT_PATH / config.from_pretrained, map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint.get("state_dict", checkpoint))
    return model.generator, device

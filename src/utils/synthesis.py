import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.utils.io_utils import ROOT_PATH

SYNTHESIS_CONFIG = ROOT_PATH / "src/configs/synthesize.yaml"
INFERENCE_CONFIG = ROOT_PATH / "src/configs/hifigan_inference.yaml"


def load_vocoder(config):
    device = config.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = instantiate(
        OmegaConf.load(ROOT_PATH / "src/configs/model/hifigan.yaml")
    ).to(device)
    if config.get("from_pretrained"):
        checkpoint_path = ROOT_PATH / config.from_pretrained
    else:
        inference_config = OmegaConf.load(INFERENCE_CONFIG)
        checkpoint_path = instantiate(inference_config.checkpoint)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint.get("state_dict", checkpoint))
    return model.generator, device

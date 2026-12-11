import warnings

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.utils.init_utils import set_random_seed, setup_saving_and_logging

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(
    version_base=None, config_path="src/configs", config_name="ljspeech_training"
)
def main(config):
    """
    Main script for training. Instantiates the model, optimizer, scheduler,
    metrics, logger, writer, and dataloaders. Runs Trainer to train and
    evaluate the model.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.trainer.seed)

    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device

    # setup data_loader instances
    # batch_transforms should be put on device
    dataloaders, batch_transforms = get_dataloaders(config, device)
    epoch_len = config.trainer.get("epoch_len")
    if OmegaConf.is_missing(config.lr_scheduler, "steps_per_epoch"):
        config.lr_scheduler.steps_per_epoch = (
            len(dataloaders["train"]) if epoch_len is None else epoch_len
        )

    project_config = OmegaConf.to_container(config)
    logger = setup_saving_and_logging(config)
    writer = instantiate(config.writer, logger, project_config)

    # build model architecture, then print to console
    model = instantiate(config.model).to(device)
    if config.trainer.compile:
        for module in (model.generator, model.mpd, model.msd):
            module.compile(mode="max-autotune-no-cudagraphs")
    logger.info(model)

    # get function handles of loss and metrics
    loss_function = instantiate(config.loss_function).to(device)
    metrics = instantiate(config.metrics)

    # build optimizer, learning rate scheduler
    trainer_factory = instantiate(config.trainer_impl)
    generator_optimizer = instantiate(
        config.optimizer, params=model.generator.parameters(), _convert_="all"
    )
    discriminator_params = list(model.mpd.parameters()) + list(model.msd.parameters())
    discriminator_optimizer = instantiate(
        config.discriminator_optimizer, params=discriminator_params, _convert_="all"
    )
    lr_scheduler = instantiate(config.lr_scheduler, optimizer=generator_optimizer)

    trainer = trainer_factory(
        model=model,
        criterion=loss_function,
        metrics=metrics,
        optimizers={
            "generator": generator_optimizer,
            "discriminator": discriminator_optimizer,
        },
        lr_scheduler=lr_scheduler,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=epoch_len,
        logger=logger,
        writer=writer,
        batch_transforms=batch_transforms,
        skip_oom=config.trainer.get("skip_oom", True),
    )

    trainer.train()


if __name__ == "__main__":
    main()

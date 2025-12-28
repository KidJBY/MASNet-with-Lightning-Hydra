# test.py
import hydra
from omegaconf import DictConfig, OmegaConf, ListConfig


import torch
try:
    from omegaconf import DictConfig, ListConfig
    from omegaconf._metadata import ContainerMetadata
    torch.serialization.add_safe_globals([
        DictConfig,
        ListConfig,
        ContainerMetadata,
    ])
except ImportError:
    pass

import pytorch_lightning as pl
from models.module import MASNetLitModule
from data.dataset import UWFDataModule
from pytorch_lightning.loggers import TensorBoardLogger
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")
OmegaConf.register_new_resolver("now", lambda pattern: datetime.now().strftime(pattern))


@hydra.main(config_path="../conf", config_name="test", version_base="1.3")
def main(cfg: DictConfig) -> None:
    print("Test Config:")
    print(OmegaConf.to_yaml(cfg))

    checkpoint_path = cfg.checkpoint_path
    model = MASNetLitModule.load_from_checkpoint(
        checkpoint_path,
        map_location="cuda",
        weights_only=False
    )

    datamodule = UWFDataModule(cfg)

    logger = TensorBoardLogger(
        save_dir=cfg.logger.save_dir,
        name=cfg.logger.name,
        version=cfg.logger.version,
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        logger=logger,
        precision=cfg.precision,
        default_root_dir=cfg.work_dir,
    )

    trainer.test(model=model, datamodule=datamodule)

if __name__ == "__main__":
    main()
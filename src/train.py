# train.py
import hydra
from PIL.features import modules
from pytorch_lightning.callbacks import ModelCheckpoint, Callback, EarlyStopping, LearningRateMonitor
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from models.module import MASNetLitModule
from data.dataset import UWFDataModule
from pytorch_lightning.loggers import TensorBoardLogger
from datetime import datetime

import warnings
warnings.filterwarnings("ignore")

OmegaConf.register_new_resolver("now", lambda pattern: datetime.now().strftime(pattern))

@hydra.main(config_path="../conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))

    # 设置tensorboard
    logger = TensorBoardLogger(
        save_dir=cfg.logger.save_dir,
        name=cfg.logger.name,
        version=cfg.logger.version,
    )

    pl.seed_everything(cfg.seed)

    model = MASNetLitModule(cfg)
    datamodule = UWFDataModule(cfg)

    callbacks = []
    if "callbacks" in cfg and cfg.callbacks is not None:
        for cb_conf in cfg.callbacks:
            cb = hydra.utils.instantiate(cb_conf)
            callbacks.append(cb)

    trainer = pl.Trainer(
        **cfg.trainer,
        logger=logger,
        precision=cfg.precision,
        callbacks=callbacks,
        default_root_dir=cfg.work_dir,
    )

    trainer.fit(model=model, datamodule=datamodule)

if __name__ == "__main__":
    main()
from pytorch_lightning import LightningDataModule
from data.components.loader import *
from omegaconf import OmegaConf, DictConfig
from torch.utils.data import DataLoader

class UWFDataModule(LightningDataModule):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.data_cfg = cfg.data

    def prepare_data(self) -> None:
        pass

    def setup(self, stage):
        self.train_dataset = isic_loader(path_Data=self.data_cfg.data_path, train=True)
        self.val_dataset = isic_loader(path_Data=self.data_cfg.data_path, train=False)
        self.test_dataset = isic_loader(path_Data=self.data_cfg.data_path, train=False, Test=True)


    def train_dataloader(self):
        train_dataloader = DataLoader(self.train_dataset,
                                  batch_size=self.data_cfg.batch_size,
                                  shuffle=True,
                                  pin_memory=True,
                                  num_workers=self.data_cfg.num_workers)
        return train_dataloader

    def val_dataloader(self):
        val_dataloader = DataLoader(self.val_dataset,
                                batch_size=1,
                                shuffle=False,
                                pin_memory=True,
                                num_workers=self.data_cfg.num_workers,
                                drop_last=True)
        return val_dataloader

    def test_dataloader(self):
        test_dataloader = DataLoader(self.test_dataset,
                                 batch_size=1,
                                 shuffle=False,
                                 pin_memory=True,
                                 num_workers=self.data_cfg.num_workers,
                                 drop_last=True)

        return test_dataloader


















from torch.utils.data import Dataset
from scipy import ndimage
from utils import *
import numpy as np
import torch
import random
# ===== normalize over the dataset 
def dataset_normalized(imgs):
    imgs_normalized = np.empty(imgs.shape)
    imgs_std = np.std(imgs)
    imgs_mean = np.mean(imgs)
    imgs_normalized = (imgs-imgs_mean)/imgs_std
    for i in range(imgs.shape[0]):
        imgs_normalized[i] = ((imgs_normalized[i] - np.min(imgs_normalized[i])) / (np.max(imgs_normalized[i])-np.min(imgs_normalized[i])))*255
    return imgs_normalized

class isic_loader(Dataset):
    def __init__(self, path_Data, train=True, Test=False):
        super(isic_loader, self).__init__()
        self.train = train

        if train:
            self.data = np.load(path_Data + 'data_train.npy')  # (N, H, W), uint8
            self.mask = np.load(path_Data + 'mask_train.npy')  # (N, H, W), uint8
        else:
            if Test:
                self.data = np.load(path_Data + 'data_test.npy')
                self.mask = np.load(path_Data + 'mask_test.npy')
            else:
                self.data = np.load(path_Data + 'data_val.npy')
                self.mask = np.load(path_Data + 'mask_val.npy')

        # 归一化到 [0,1] 并转为 float32
        self.data = self.data.astype(np.float32) / 255.0
        self.mask = self.mask.astype(np.float32) / 255.0
        self.mask = np.expand_dims(self.mask, axis=-1)  # (N, H, W, 1)

    def __getitem__(self, indx):
        img = self.data[indx]      # (H, W)
        seg = self.mask[indx]      # (H, W, 1)

        if self.train:
            if random.random() > 0.5:
                img, seg = self.random_flip(img, seg)
            if random.random() > 0.5:
                img, seg = self.random_rotate(img, seg)

        img = torch.from_numpy(img.copy()).float().unsqueeze(0)  # (1, H, W)
        seg = torch.from_numpy(seg.copy()).float().permute(2, 0, 1)  # (1, H, W)

        return img, seg

    def random_flip(self, image, label):
        axis = np.random.randint(0, 2)
        image = np.flip(image, axis=axis).copy()
        label = np.flip(label, axis=axis).copy()
        return image, label

    def random_rotate(self, image, label):
        angle = np.random.uniform(-20, 20)
        image = ndimage.rotate(image, angle, order=1, reshape=False, mode='constant', cval=0)
        label = ndimage.rotate(label, angle, order=0, reshape=False, mode='constant', cval=0)
        return image, label

    def __len__(self):
        return len(self.data)


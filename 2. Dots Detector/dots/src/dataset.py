import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # ...\dots\src
PROJECT_DIR = os.path.dirname(BASE_DIR)                 # ...\dots

def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    if not os.path.exists(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)

class BrailleSegDataset(Dataset):
    def __init__(self, split_file, mask_dir, use_rgb=False):
        with open(split_file, "r", encoding="utf-8") as f:
            self.image_paths = [x.strip() for x in f.read().splitlines() if x.strip()]

        self.mask_dir = mask_dir
        self.use_rgb = use_rgb

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        mask_path = os.path.join(self.mask_dir, f"{img_name}.png")

        if self.use_rgb:
            image = imread_unicode(img_path, cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"No se pudo leer imagen: {img_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_h, image_w = image.shape[:2]
            image = image.astype(np.float32) / 255.0
            image = np.transpose(image, (2, 0, 1))
        else:
            image = imread_unicode(img_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(f"No se pudo leer imagen: {img_path}")
            image_h, image_w = image.shape[:2]
            image = image.astype(np.float32) / 255.0
            image = image[None, :, :]

        mask = imread_unicode(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            mask = np.zeros((image_h, image_w), dtype=np.uint8)

        mask = (mask > 0).astype(np.float32)
        mask = mask[None, :, :]

        return torch.tensor(image, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32)
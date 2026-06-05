import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    if not os.path.exists(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)

def resolve_image_path(path, images_dir):
    path = path.strip()
    if os.path.isfile(path):
        return path

    candidate = os.path.join(images_dir, os.path.basename(path))
    if os.path.isfile(candidate):
        return candidate

    return path

class BrailleSegDataset(Dataset):
    def __init__(self, split_file, mask_dir, images_dir=None, use_rgb=False, label_mode="multiclass"):
        with open(split_file, "r", encoding="utf-8") as f:
            raw_paths = [x.strip() for x in f.read().splitlines() if x.strip()]

        if images_dir is None:
            images_dir = os.path.join(os.path.dirname(mask_dir), "images")

        resolved = [resolve_image_path(p, images_dir) for p in raw_paths]
        self.image_paths = [p for p in resolved if os.path.isfile(p)]
        skipped = len(resolved) - len(self.image_paths)
        if skipped > 0:
            print(f"[WARN] BrailleSegDataset omitió {skipped} rutas sin imagen ({split_file})")
        if len(self.image_paths) == 0:
            raise FileNotFoundError(f"No hay imágenes válidas en el split: {split_file}")

        if label_mode not in ("multiclass", "punto_only"):
            raise ValueError(f"label_mode desconocido: {label_mode}")

        self.mask_dir = mask_dir
        self.use_rgb = use_rgb
        self.label_mode = label_mode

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
            h, w = image.shape[:2]
            image = image.astype(np.float32) / 255.0
            image = np.transpose(image, (2, 0, 1))
        else:
            image = imread_unicode(img_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise FileNotFoundError(f"No se pudo leer imagen: {img_path}")
            h, w = image.shape[:2]
            image = image.astype(np.float32) / 255.0
            image = image[None, :, :]

        mask = imread_unicode(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            mask = np.zeros((h, w), dtype=np.uint8)

        if self.label_mode == "punto_only":
            mask = np.where(mask == 1, 1, 0).astype(np.uint8)

        mask = mask.astype(np.int64)

        return (
            torch.tensor(image, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.long)
        )
"""Configuración y utilidades para tiles en 3 niveles de zoom."""

import os
from dataclasses import dataclass

import cv2
import numpy as np

NUM_ZOOM_LEVELS = 3
POINT_RADIUS_Z0 = 4


@dataclass(frozen=True)
class ZoomLevel:
    level_id: int
    name: str
    crop_size: int
    tile_size: int
    stride: int

    @property
    def scale_factor(self):
        return self.crop_size / self.tile_size


# z0: más zoom (tiles actuales). z1/z2: zoom out (recorte mayor, redimensionado a tile_size).
ZOOM_LEVELS = (
    ZoomLevel(0, "z0", crop_size=256, tile_size=256, stride=192),
    ZoomLevel(1, "z1", crop_size=512, tile_size=256, stride=384),
    ZoomLevel(2, "z2", crop_size=1024, tile_size=256, stride=768),
)


def get_zoom_level(level_id_or_name):
    if isinstance(level_id_or_name, ZoomLevel):
        return level_id_or_name
    if isinstance(level_id_or_name, int):
        return ZOOM_LEVELS[level_id_or_name]
    name = str(level_id_or_name).strip().lower()
    for zl in ZOOM_LEVELS:
        if zl.name == name:
            return zl
    raise ValueError(f"Nivel de zoom desconocido: {level_id_or_name}")


def tiles_images_dir(project_dir, zoom):
    zl = get_zoom_level(zoom)
    return os.path.join(project_dir, "tiles", "images", zl.name)


def tiles_masks_dir(project_dir, zoom):
    zl = get_zoom_level(zoom)
    return os.path.join(project_dir, "tiles", "masks", zl.name)


def tiles_masks_preview_dir(project_dir, zoom):
    zl = get_zoom_level(zoom)
    return os.path.join(project_dir, "tiles", "masks_preview", zl.name)


def split_path(project_dir, split_name, zoom):
    zl = get_zoom_level(zoom)
    return os.path.join(project_dir, "splits", f"{split_name}_{zl.name}.txt")


def model_zoom_dir(run_dir, zoom):
    zl = get_zoom_level(zoom)
    return os.path.join(run_dir, zl.name)


def point_radius_for_zoom(zoom):
    zl = get_zoom_level(zoom)
    factor = max(1, zl.crop_size // zl.tile_size)
    return max(1, POINT_RADIUS_Z0 // factor)


def page_to_tile_point(px, py, zoom):
    zl = get_zoom_level(zoom)
    factor = zl.crop_size / zl.tile_size
    return int(round(px / factor)), int(round(py / factor))


def compute_tile_positions(full_size, zoom):
    zl = get_zoom_level(zoom)
    tile_size = zl.crop_size
    stride = zl.stride

    if full_size <= tile_size:
        return [0]

    positions = list(range(0, full_size - tile_size + 1, stride))
    if positions[-1] != full_size - tile_size:
        positions.append(full_size - tile_size)
    return positions


def extract_tile_from_image(image, x0, y0, zoom):
    zl = get_zoom_level(zoom)
    crop_size = zl.crop_size
    tile_size = zl.tile_size

    if len(image.shape) == 2:
        crop = np.zeros((crop_size, crop_size), dtype=image.dtype)
    else:
        crop = np.zeros((crop_size, crop_size, 3), dtype=image.dtype)

    h, w = image.shape[:2]
    x_end = min(x0 + crop_size, w)
    y_end = min(y0 + crop_size, h)
    valid_w = max(0, x_end - x0)
    valid_h = max(0, y_end - y0)

    if valid_w > 0 and valid_h > 0:
        region = image[y0:y_end, x0:x_end]
        crop[0:valid_h, 0:valid_w] = region

    if crop_size == tile_size:
        return crop

    return cv2.resize(crop, (tile_size, tile_size), interpolation=cv2.INTER_AREA)


def merge_tiles_probs_to_page(page_group_df, pred_probs_dir, num_classes, zoom):
    """Fusiona probabilidades de tiles al tamaño de página (soporta crop > tile_size)."""
    zl = get_zoom_level(zoom)
    page_width = int(page_group_df["page_width"].iloc[0])
    page_height = int(page_group_df["page_height"].iloc[0])

    sum_probs = np.zeros((num_classes, page_height, page_width), dtype=np.float32)
    count_mask = np.zeros((page_height, page_width), dtype=np.float32)
    used_tiles = 0

    for _, row in page_group_df.iterrows():
        tile_name = row["tile_name"]
        x0 = int(row["x0"])
        y0 = int(row["y0"])
        crop_size = int(row.get("crop_size", zl.crop_size))

        npy_name = os.path.splitext(tile_name)[0] + ".npy"
        prob_path = os.path.join(pred_probs_dir, npy_name)
        if not os.path.exists(prob_path):
            continue

        probs = np.load(prob_path)
        _, th, tw = probs.shape

        if crop_size != tw or crop_size != th:
            resized = np.zeros((num_classes, crop_size, crop_size), dtype=np.float32)
            for c in range(num_classes):
                resized[c] = cv2.resize(
                    probs[c], (crop_size, crop_size), interpolation=cv2.INTER_LINEAR
                )
            probs = resized

        y1 = min(y0 + crop_size, page_height)
        x1 = min(x0 + crop_size, page_width)
        valid_h = y1 - y0
        valid_w = x1 - x0

        sum_probs[:, y0:y1, x0:x1] += probs[:, :valid_h, :valid_w]
        count_mask[y0:y1, x0:x1] += 1.0
        used_tiles += 1

    avg_probs = np.divide(
        sum_probs,
        count_mask[None, :, :],
        out=np.zeros_like(sum_probs),
        where=count_mask[None, :, :] > 0,
    )
    pred_mask = np.argmax(avg_probs, axis=0).astype(np.uint8)
    return avg_probs, pred_mask, used_tiles


def vote_multiscale_probs(probs_list):
    """Votación suave: promedio de probabilidades por nivel de zoom."""
    if not probs_list:
        raise ValueError("Se requiere al menos un mapa de probabilidades para votar.")

    stacked = np.stack(probs_list, axis=0)
    voted = np.mean(stacked, axis=0)
    pred_mask = np.argmax(voted, axis=0).astype(np.uint8)
    return voted, pred_mask

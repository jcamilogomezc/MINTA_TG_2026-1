import os
import json
import cv2
import numpy as np
from glob import glob

from multiscale import (
    ZOOM_LEVELS,
    get_zoom_level,
    page_to_tile_point,
    point_radius_for_zoom,
    tiles_images_dir,
    tiles_masks_dir,
    tiles_masks_preview_dir,
)
from utils import imread_unicode, imwrite_unicode, list_image_files, ensure_dir

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

LABELS_DIR = os.path.join(PROJECT_DIR, "tiles", "labels_anylabeling")

CLASS_MAP = {
    "punto_braille": 1,
    "hueco_braille": 2,
}

PREVIEW_CLASS_VALUES = {
    0: 0,
    1: 127,
    2: 255,
}


def build_json_index(labels_dir):
    json_paths = glob(os.path.join(labels_dir, "**", "*.json"), recursive=True)
    index = {}
    duplicates = {}

    for path in json_paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem in index:
            duplicates.setdefault(stem, [index[stem]])
            duplicates[stem].append(path)
        else:
            index[stem] = path

    return index, duplicates, json_paths


def draw_point_shape(mask, shape, zoom):
    label = shape.get("label", "").strip()
    shape_type = shape.get("shape_type", "")
    points = shape.get("points", [])

    if label not in CLASS_MAP:
        return False

    if shape_type != "point" or len(points) < 1:
        return False

    class_id = CLASS_MAP[label]
    px, py = points[0]
    cx, cy = page_to_tile_point(px, py, zoom)
    radius = point_radius_for_zoom(zoom)

    h, w = mask.shape[:2]
    if cx < 0 or cy < 0 or cx >= w or cy >= h:
        return False

    cv2.circle(mask, (cx, cy), radius, color=class_id, thickness=-1)
    return True


def mask_to_preview(mask):
    preview = np.zeros_like(mask)
    for class_id, value in PREVIEW_CLASS_VALUES.items():
        preview[mask == class_id] = value
    return preview


def process_zoom_level(zoom, json_index):
    zl = get_zoom_level(zoom)
    images_dir = tiles_images_dir(PROJECT_DIR, zl)
    masks_dir = tiles_masks_dir(PROJECT_DIR, zl)
    preview_dir = tiles_masks_preview_dir(PROJECT_DIR, zl)

    ensure_dir(masks_dir)
    ensure_dir(preview_dir)

    image_paths = list_image_files(images_dir)
    total = 0
    with_json = 0
    without_json = 0
    with_dots = 0
    shapes_drawn = 0
    shapes_skipped = 0

    for img_path in image_paths:
        img = imread_unicode(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[WARN] No se pudo leer imagen: {img_path}")
            continue

        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        stem = os.path.splitext(os.path.basename(img_path))[0]
        json_path = json_index.get(stem)

        if json_path is not None and os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for shape in data.get("shapes", []):
                if draw_point_shape(mask, shape, zl):
                    shapes_drawn += 1
                else:
                    shapes_skipped += 1

            if np.count_nonzero(mask) > 0:
                with_dots += 1
            with_json += 1
        else:
            without_json += 1

        imwrite_unicode(os.path.join(masks_dir, stem + ".png"), mask)
        imwrite_unicode(os.path.join(preview_dir, stem + ".png"), mask_to_preview(mask))
        total += 1

    print(
        f"\n[{zl.name}] tiles={total} con_json={with_json} con_puntos={with_dots} "
        f"sin_json={without_json} formas={shapes_drawn}/{shapes_skipped + shapes_drawn}"
    )
    return total


def main():
    print("BASE_DIR   :", BASE_DIR)
    print("PROJECT_DIR:", PROJECT_DIR)
    print("LABELS_DIR :", LABELS_DIR)

    json_index, duplicates, all_jsons = build_json_index(LABELS_DIR)
    print(f"JSON indexados: {len(json_index)}")
    if duplicates:
        print(f"[WARN] {len(duplicates)} nombres de JSON duplicados.")

    grand_total = 0
    for zl in ZOOM_LEVELS:
        grand_total += process_zoom_level(zl, json_index)

    print(f"\nMáscaras multiclase generadas para {len(ZOOM_LEVELS)} niveles de zoom.")
    print(f"Total tiles procesados: {grand_total}")
    print(
        "Nota: tiles/masks/<zN>/ usa IDs de clase (0,1,2). "
        "Revisa tiles/masks_preview/<zN>/ para visualización."
    )


if __name__ == "__main__":
    main()

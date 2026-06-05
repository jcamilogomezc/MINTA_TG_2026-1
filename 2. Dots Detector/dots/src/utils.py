import os
import re
import cv2
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

VALID_IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]

CLASS_ID_TO_NAME = {
    0: "background",
    1: "punto_braille",
    2: "hueco_braille",
}

CLASS_NAME_TO_ID = {v: k for k, v in CLASS_ID_TO_NAME.items()}

# Valores para visualización (no usar en entrenamiento ni métricas).
PREVIEW_CLASS_VALUES = {
    0: 0,
    1: 127,
    2: 255,
}

MASK_COLOR_BGR = {
    0: (0, 0, 0),
    1: (0, 0, 255),
    2: (255, 0, 0),
}

DEFAULT_MASK_DILATE = 4

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    if not os.path.exists(path):
        return None
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)

def imwrite_unicode(path, image):
    ext = os.path.splitext(path)[1]
    if ext == "":
        ext = ".png"
        path = path + ext
    ok, buffer = cv2.imencode(ext, image)
    if ok:
        buffer.tofile(path)
    return ok

def list_image_files(folder):
    if not os.path.exists(folder):
        return []
    files = []
    for name in sorted(os.listdir(folder)):
        ext = os.path.splitext(name)[1].lower()
        if ext in VALID_IMAGE_EXTS:
            files.append(os.path.join(folder, name))
    return files

def tile_name_from_coords(page_id, x0, y0, ext=".png"):
    return f"{page_id}__x{x0:04d}_y{y0:04d}{ext}"

def parse_tile_name(tile_name):
    base = os.path.splitext(os.path.basename(tile_name))[0]
    match = re.match(r"^(?P<page_id>.+)__x(?P<x>\d+)_y(?P<y>\d+)$", base)
    if match is None:
        raise ValueError(f"No se pudo parsear tile_name: {tile_name}")
    return {
        "page_id": match.group("page_id"),
        "x0": int(match.group("x")),
        "y0": int(match.group("y")),
    }

def _dilate_class_pixels(mask, class_id, dilate_px):
    if dilate_px <= 0:
        return mask == class_id

    binary = np.where(mask == class_id, 255, 0).astype(np.uint8)
    if not np.any(binary):
        return np.zeros(mask.shape, dtype=bool)

    k = dilate_px * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    dilated = cv2.dilate(binary, kernel)
    return dilated > 0


def mask_to_preview(mask, dilate_px=DEFAULT_MASK_DILATE):
    preview = np.zeros(mask.shape[:2], dtype=np.uint8)
    preview[mask == 0] = PREVIEW_CLASS_VALUES[0]

    for class_id in (1, 2):
        region = _dilate_class_pixels(mask, class_id, dilate_px)
        preview[region] = PREVIEW_CLASS_VALUES[class_id]

    return preview


def mask_to_color(mask, dilate_px=DEFAULT_MASK_DILATE):
    color = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    color[mask == 0] = MASK_COLOR_BGR[0]

    for class_id in (1, 2):
        region = _dilate_class_pixels(mask, class_id, dilate_px)
        color[region] = MASK_COLOR_BGR[class_id]

    return color


def save_mask_visualizations(mask, base_path_without_ext, dilate_px=DEFAULT_MASK_DILATE):
    """Guarda máscara con IDs de clase, preview en escala de grises y versión a color."""
    imwrite_unicode(base_path_without_ext + ".png", mask)
    imwrite_unicode(
        base_path_without_ext + "_preview.png",
        mask_to_preview(mask, dilate_px=dilate_px),
    )
    imwrite_unicode(
        base_path_without_ext + "_color.png",
        mask_to_color(mask, dilate_px=dilate_px),
    )


def make_overlay_multiclass(image, mask, alpha=0.30):
    if image is None or mask is None:
        return None

    if len(image.shape) == 2:
        image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        image_bgr = image.copy()

    color_mask = np.zeros_like(image_bgr)
    color_mask[mask == 1] = (0, 0, 255)     # rojo
    color_mask[mask == 2] = (255, 0, 0)     # azul

    blended = cv2.addWeighted(image_bgr, 1.0 - alpha, color_mask, alpha, 0)
    return blended

def connected_components_to_df_by_class(mask, class_id, min_area=5, max_area=5000):
    binary = np.where(mask == class_id, 255, 0).astype(np.uint8)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    rows = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue

        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        cx, cy = centroids[label_id]

        rows.append({
            "class_id": int(class_id),
            "class_name": CLASS_ID_TO_NAME.get(int(class_id), str(class_id)),
            "component_id": int(label_id),
            "cx": float(cx),
            "cy": float(cy),
            "area": area,
            "x": x,
            "y": y,
            "w": w,
            "h": h
        })

    return pd.DataFrame(rows)

def merge_tiles_average_multiclass(page_group_df, pred_probs_dir, num_classes, zoom=None):
    if zoom is not None:
        from multiscale import merge_tiles_probs_to_page
        return merge_tiles_probs_to_page(page_group_df, pred_probs_dir, num_classes, zoom)

    page_width = int(page_group_df["page_width"].iloc[0])
    page_height = int(page_group_df["page_height"].iloc[0])

    sum_probs = np.zeros((num_classes, page_height, page_width), dtype=np.float32)
    count_mask = np.zeros((page_height, page_width), dtype=np.float32)

    used_tiles = 0

    for _, row in page_group_df.iterrows():
        tile_name = row["tile_name"]
        x0 = int(row["x0"])
        y0 = int(row["y0"])
        crop_size = int(row.get("crop_size", row.get("tile_size", 256)))

        npy_name = os.path.splitext(tile_name)[0] + ".npy"
        prob_path = os.path.join(pred_probs_dir, npy_name)
        if not os.path.exists(prob_path):
            continue

        probs = np.load(prob_path)
        _, h, w = probs.shape

        if crop_size != w or crop_size != h:
            resized = np.zeros((num_classes, crop_size, crop_size), dtype=np.float32)
            for c in range(num_classes):
                resized[c] = cv2.resize(
                    probs[c], (crop_size, crop_size), interpolation=cv2.INTER_LINEAR
                )
            probs = resized
            h = w = crop_size

        y1 = min(y0 + h, page_height)
        x1 = min(x0 + w, page_width)

        valid_h = y1 - y0
        valid_w = x1 - x0

        sum_probs[:, y0:y1, x0:x1] += probs[:, :valid_h, :valid_w]
        count_mask[y0:y1, x0:x1] += 1.0
        used_tiles += 1

    avg_probs = np.divide(
        sum_probs,
        count_mask[None, :, :],
        out=np.zeros_like(sum_probs),
        where=count_mask[None, :, :] > 0
    )

    pred_mask = np.argmax(avg_probs, axis=0).astype(np.uint8)
    return avg_probs, pred_mask, used_tiles
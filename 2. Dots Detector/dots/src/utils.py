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

def merge_tiles_average_multiclass(page_group_df, pred_probs_dir, num_classes):
    page_width = int(page_group_df["page_width"].iloc[0])
    page_height = int(page_group_df["page_height"].iloc[0])

    sum_probs = np.zeros((num_classes, page_height, page_width), dtype=np.float32)
    count_mask = np.zeros((page_height, page_width), dtype=np.float32)

    used_tiles = 0

    for _, row in page_group_df.iterrows():
        tile_name = row["tile_name"]
        x0 = int(row["x0"])
        y0 = int(row["y0"])

        npy_name = os.path.splitext(tile_name)[0] + ".npy"
        prob_path = os.path.join(pred_probs_dir, npy_name)
        if not os.path.exists(prob_path):
            continue

        probs = np.load(prob_path)  # [C, H, W]
        _, h, w = probs.shape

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
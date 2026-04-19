import os
import re
import cv2
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # ...\dots\src
PROJECT_DIR = os.path.dirname(BASE_DIR)                 # ...\dots

VALID_IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

def file_exists(path):
    return os.path.exists(path)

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

def resolve_image_path(folder, stem):
    for ext in VALID_IMAGE_EXTS:
        candidate = os.path.join(folder, stem + ext)
        if os.path.exists(candidate):
            return candidate
    return None

def normalize_gray(image):
    if image is None:
        return None
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = image.astype(np.float32) / 255.0
    return image

def binarize_mask(mask, threshold=127):
    if mask is None:
        return None
    if mask.dtype != np.uint8:
        mask = np.clip(mask, 0, 255).astype(np.uint8)
    binary = np.where(mask >= threshold, 255, 0).astype(np.uint8)
    return binary

def make_overlay(image, mask, color=(0, 0, 255), alpha=0.25):
    if image is None or mask is None:
        return None

    if len(image.shape) == 2:
        image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        image_bgr = image.copy()

    overlay = image_bgr.copy()
    overlay[mask > 0] = color
    blended = cv2.addWeighted(image_bgr, 1.0 - alpha, overlay, alpha, 0)
    return blended

def draw_points_on_image(image, points_df, radius=3, color=(0, 255, 0), thickness=-1):
    if image is None:
        return None

    if len(image.shape) == 2:
        out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        out = image.copy()

    if points_df is None or len(points_df) == 0:
        return out

    for _, row in points_df.iterrows():
        x = int(round(row["cx"]))
        y = int(round(row["cy"]))
        cv2.circle(out, (x, y), radius, color, thickness)

    return out

def connected_components_to_df(binary_mask, min_area=5, max_area=5000):
    if binary_mask is None:
        return pd.DataFrame(columns=["component_id", "cx", "cy", "area", "x", "y", "w", "h"])

    binary_mask = binarize_mask(binary_mask, threshold=127)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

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

def parse_tile_name(tile_name):
    """
    Espera nombres tipo:
    IMG_0575_final__x0192_y0768.png
    o
    IMG_0575_final__x0192_y0768
    """
    base = os.path.splitext(os.path.basename(tile_name))[0]
    match = re.match(r"^(?P<page_id>.+)__x(?P<x>\d+)_y(?P<y>\d+)$", base)
    if match is None:
        raise ValueError(f"No se pudo parsear tile_name: {tile_name}")

    page_id = match.group("page_id")
    x0 = int(match.group("x"))
    y0 = int(match.group("y"))

    return {
        "page_id": page_id,
        "x0": x0,
        "y0": y0
    }

def tile_name_from_coords(page_id, x0, y0, ext=".png"):
    return f"{page_id}__x{x0:04d}_y{y0:04d}{ext}"

def load_tiles_index(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"No existe tiles_index.csv: {csv_path}")

    df = pd.read_csv(csv_path)

    required_cols = {"tile_name", "tile_path", "page_id", "x0", "y0", "tile_size", "page_width", "page_height"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Faltan columnas en tiles_index.csv: {missing_cols}")

    return df

def resolve_rectified_image(rectified_dir, page_id):
    for ext in VALID_IMAGE_EXTS:
        candidate = os.path.join(rectified_dir, page_id + ext)
        if os.path.exists(candidate):
            return candidate
    return None

def mask_to_probability(mask):
    if mask is None:
        return None
    return mask.astype(np.float32) / 255.0

def probability_to_mask(prob_map, threshold=0.5):
    prob_map = np.asarray(prob_map, dtype=np.float32)
    mask = (prob_map >= threshold).astype(np.uint8) * 255
    return mask

def merge_tiles_average(page_group_df, pred_masks_dir):
    page_width = int(page_group_df["page_width"].iloc[0])
    page_height = int(page_group_df["page_height"].iloc[0])

    sum_mask = np.zeros((page_height, page_width), dtype=np.float32)
    count_mask = np.zeros((page_height, page_width), dtype=np.float32)

    used_tiles = 0

    for _, row in page_group_df.iterrows():
        tile_name = row["tile_name"]
        x0 = int(row["x0"])
        y0 = int(row["y0"])

        pred_path = os.path.join(pred_masks_dir, tile_name)
        if not os.path.exists(pred_path):
            continue

        pred = imread_unicode(pred_path, cv2.IMREAD_GRAYSCALE)
        if pred is None:
            continue

        pred = mask_to_probability(pred)

        h, w = pred.shape[:2]
        y1 = min(y0 + h, page_height)
        x1 = min(x0 + w, page_width)

        valid_h = y1 - y0
        valid_w = x1 - x0

        sum_mask[y0:y1, x0:x1] += pred[:valid_h, :valid_w]
        count_mask[y0:y1, x0:x1] += 1.0
        used_tiles += 1

    avg_mask = np.divide(
        sum_mask,
        count_mask,
        out=np.zeros_like(sum_mask),
        where=count_mask > 0
    )

    return avg_mask, used_tiles

def save_points_csv(points_df, csv_path):
    ensure_dir(os.path.dirname(csv_path))
    if points_df is None:
        points_df = pd.DataFrame(columns=["component_id", "cx", "cy", "area", "x", "y", "w", "h"])
    points_df.to_csv(csv_path, index=False)

def print_path_debug(name, path):
    print(f"{name}: {path} | exists={os.path.exists(path)}")
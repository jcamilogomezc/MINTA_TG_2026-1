import os
import cv2
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # ...\dots\src
PROJECT_DIR = os.path.dirname(BASE_DIR)                 # ...\dots

TILES_INDEX_CSV = os.path.join(PROJECT_DIR, "metadata", "tiles_index.csv")
PRED_MASKS_DIR = os.path.join(PROJECT_DIR, "runs", "exp_001", "pred_masks")
RECTIFIED_DIR = os.path.join(PROJECT_DIR, "imgs_rectified")

OUT_MERGED_MASKS_DIR = os.path.join(PROJECT_DIR, "runs", "exp_001", "merged_masks")
OUT_MERGED_OVERLAYS_DIR = os.path.join(PROJECT_DIR, "runs", "exp_001", "merged_overlays")
OUT_POINTS_CSV_DIR = os.path.join(PROJECT_DIR, "runs", "exp_001", "points_csv")

os.makedirs(OUT_MERGED_MASKS_DIR, exist_ok=True)
os.makedirs(OUT_MERGED_OVERLAYS_DIR, exist_ok=True)
os.makedirs(OUT_POINTS_CSV_DIR, exist_ok=True)

THRESH_BINARY = 127
MIN_COMPONENT_AREA = 5
MAX_COMPONENT_AREA = 5000

VALID_IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]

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

def resolve_rectified_image(page_id):
    for ext in VALID_IMAGE_EXTS:
        candidate = os.path.join(RECTIFIED_DIR, page_id + ext)
        if os.path.exists(candidate):
            return candidate
    return None

def make_overlay(image, mask):
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    overlay = image.copy()
    overlay[mask > 0] = (0, 0, 255)
    blended = cv2.addWeighted(image, 0.75, overlay, 0.25, 0)
    return blended

def extract_points_from_mask(binary_mask):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

    rows = []
    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]

        if area < MIN_COMPONENT_AREA or area > MAX_COMPONENT_AREA:
            continue

        x = stats[label_id, cv2.CC_STAT_LEFT]
        y = stats[label_id, cv2.CC_STAT_TOP]
        w = stats[label_id, cv2.CC_STAT_WIDTH]
        h = stats[label_id, cv2.CC_STAT_HEIGHT]
        cx, cy = centroids[label_id]

        rows.append({
            "component_id": label_id,
            "cx": float(cx),
            "cy": float(cy),
            "area": int(area),
            "x": int(x),
            "y": int(y),
            "w": int(w),
            "h": int(h)
        })

    return rows

print("BASE_DIR:", BASE_DIR)
print("PROJECT_DIR:", PROJECT_DIR)
print("TILES_INDEX_CSV:", TILES_INDEX_CSV)
print("PRED_MASKS_DIR:", PRED_MASKS_DIR)
print("RECTIFIED_DIR:", RECTIFIED_DIR)

if not os.path.exists(TILES_INDEX_CSV):
    raise FileNotFoundError(f"No existe tiles_index.csv: {TILES_INDEX_CSV}")

if not os.path.exists(PRED_MASKS_DIR):
    raise FileNotFoundError(f"No existe la carpeta de máscaras predichas: {PRED_MASKS_DIR}")

tiles_df = pd.read_csv(TILES_INDEX_CSV)

required_cols = {"tile_name", "page_id", "x0", "y0", "tile_size", "page_width", "page_height"}
missing_cols = required_cols - set(tiles_df.columns)
if missing_cols:
    raise ValueError(f"Faltan columnas en tiles_index.csv: {missing_cols}")

grouped = tiles_df.groupby("page_id")

for page_id, group in grouped:
    page_width = int(group["page_width"].iloc[0])
    page_height = int(group["page_height"].iloc[0])

    sum_mask = np.zeros((page_height, page_width), dtype=np.float32)
    count_mask = np.zeros((page_height, page_width), dtype=np.float32)

    used_tiles = 0

    for _, row in group.iterrows():
        tile_name = row["tile_name"]
        x0 = int(row["x0"])
        y0 = int(row["y0"])
        tile_size = int(row["tile_size"])

        pred_path = os.path.join(PRED_MASKS_DIR, tile_name)
        if not os.path.exists(pred_path):
            print(f"[WARN] No existe predicción para tile: {pred_path}")
            continue

        pred = imread_unicode(pred_path, cv2.IMREAD_GRAYSCALE)
        if pred is None:
            print(f"[WARN] No se pudo leer predicción: {pred_path}")
            continue

        pred = pred.astype(np.float32) / 255.0

        h, w = pred.shape[:2]
        y1 = min(y0 + h, page_height)
        x1 = min(x0 + w, page_width)

        valid_h = y1 - y0
        valid_w = x1 - x0

        sum_mask[y0:y1, x0:x1] += pred[:valid_h, :valid_w]
        count_mask[y0:y1, x0:x1] += 1.0

        used_tiles += 1

    if used_tiles == 0:
        print(f"[WARN] No hubo tiles válidos para page_id={page_id}")
        continue

    avg_mask = np.divide(
        sum_mask,
        count_mask,
        out=np.zeros_like(sum_mask),
        where=count_mask > 0
    )

    merged_mask = (avg_mask >= 0.5).astype(np.uint8) * 255

    merged_mask_path = os.path.join(OUT_MERGED_MASKS_DIR, f"{page_id}.png")
    imwrite_unicode(merged_mask_path, merged_mask)

    rectified_path = resolve_rectified_image(page_id)
    if rectified_path is not None:
        page_img = imread_unicode(rectified_path, cv2.IMREAD_COLOR)
        if page_img is not None:
            overlay = make_overlay(page_img, merged_mask)
            overlay_path = os.path.join(OUT_MERGED_OVERLAYS_DIR, f"{page_id}.png")
            imwrite_unicode(overlay_path, overlay)
        else:
            print(f"[WARN] No se pudo leer imagen rectificada: {rectified_path}")
    else:
        print(f"[WARN] No se encontró imagen rectificada para page_id={page_id}")

    points = extract_points_from_mask(merged_mask)
    points_df = pd.DataFrame(points)

    points_csv_path = os.path.join(OUT_POINTS_CSV_DIR, f"{page_id}.csv")
    points_df.to_csv(points_csv_path, index=False)

    print(f"[OK] {page_id} | tiles usados: {used_tiles} | puntos detectados: {len(points)}")

print("Merge de tiles finalizado.")
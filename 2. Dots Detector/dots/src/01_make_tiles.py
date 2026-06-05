import os
import cv2
import numpy as np
import pandas as pd

from multiscale import ZOOM_LEVELS, extract_tile_from_image, compute_tile_positions
from utils import imread_unicode, imwrite_unicode

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

INPUT_DIR = os.path.join(PROJECT_DIR, "imgs_rectified")
META_DIR = os.path.join(PROJECT_DIR, "metadata")
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

print("BASE_DIR:", BASE_DIR)
print("PROJECT_DIR:", PROJECT_DIR)
print("INPUT_DIR:", INPUT_DIR)
print("EXISTS:", os.path.exists(INPUT_DIR))

if not os.path.exists(INPUT_DIR):
    raise FileNotFoundError(f"No existe INPUT_DIR: {INPUT_DIR}")

rows = []

for filename in sorted(os.listdir(INPUT_DIR)):
    img_path = os.path.join(INPUT_DIR, filename)
    ext = os.path.splitext(filename)[1].lower()

    if ext not in VALID_EXTS:
        continue

    img = imread_unicode(img_path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"No se pudo leer: {img_path}")
        continue

    h, w = img.shape[:2]
    page_id = os.path.splitext(filename)[0]

    for zl in ZOOM_LEVELS:
        out_dir = os.path.join(PROJECT_DIR, "tiles", "images", zl.name)
        os.makedirs(out_dir, exist_ok=True)

        ys = compute_tile_positions(h, zl)
        xs = compute_tile_positions(w, zl)

        for y in ys:
            for x in xs:
                tile = extract_tile_from_image(img, x, y, zl)
                tile_name = f"{page_id}__x{x:04d}_y{y:04d}.png"
                tile_path = os.path.join(out_dir, tile_name)

                ok = imwrite_unicode(tile_path, tile)
                if not ok:
                    print(f"No se pudo guardar tile: {tile_path}")
                    continue

                rows.append({
                    "tile_name": tile_name,
                    "tile_path": tile_path,
                    "page_id": page_id,
                    "zoom_level": zl.name,
                    "x0": x,
                    "y0": y,
                    "crop_size": zl.crop_size,
                    "tile_size": zl.tile_size,
                    "stride": zl.stride,
                    "page_width": w,
                    "page_height": h,
                })

df = pd.DataFrame(rows)
df.to_csv(os.path.join(META_DIR, "tiles_index.csv"), index=False)

for zl in ZOOM_LEVELS:
    count = int((df["zoom_level"] == zl.name).sum()) if len(df) else 0
    print(f"Tiles {zl.name} (crop={zl.crop_size}): {count}")

print(f"Tiles totales: {len(df)}")

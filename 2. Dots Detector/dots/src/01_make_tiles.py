import os
import cv2
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # ...\dots\src
PROJECT_DIR = os.path.dirname(BASE_DIR)                 # ...\dots

INPUT_DIR = os.path.join(PROJECT_DIR, "imgs_rectified")
OUT_DIR = os.path.join(PROJECT_DIR, "tiles", "images")
META_DIR = os.path.join(PROJECT_DIR, "metadata")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(META_DIR, exist_ok=True)

TILE_SIZE = 256
STRIDE = 192
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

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

    for y in range(0, h - TILE_SIZE + 1, STRIDE):
        for x in range(0, w - TILE_SIZE + 1, STRIDE):
            tile = img[y:y + TILE_SIZE, x:x + TILE_SIZE]
            tile_name = f"{page_id}__x{x:04d}_y{y:04d}.png"
            tile_path = os.path.join(OUT_DIR, tile_name)

            ok = imwrite_unicode(tile_path, tile)
            if not ok:
                print(f"No se pudo guardar tile: {tile_path}")
                continue

            rows.append({
                "tile_name": tile_name,
                "tile_path": tile_path,
                "page_id": page_id,
                "x0": x,
                "y0": y,
                "tile_size": TILE_SIZE,
                "page_width": w,
                "page_height": h
            })

df = pd.DataFrame(rows)
df.to_csv(os.path.join(META_DIR, "tiles_index.csv"), index=False)

print(f"Tiles generados: {len(df)}")
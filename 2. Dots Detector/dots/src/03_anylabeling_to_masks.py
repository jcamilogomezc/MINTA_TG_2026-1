import os
import json
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))   # ...\dots\src
PROJECT_DIR = os.path.dirname(BASE_DIR)                 # ...\dots

JSON_DIR = os.path.join(PROJECT_DIR, "tiles", "labels_anylabeling")
IMG_DIR = os.path.join(PROJECT_DIR, "tiles", "images")
OUT_MASK_DIR = os.path.join(PROJECT_DIR, "tiles", "masks")
OUT_OV_DIR = os.path.join(PROJECT_DIR, "tiles", "overlays")

os.makedirs(OUT_MASK_DIR, exist_ok=True)
os.makedirs(OUT_OV_DIR, exist_ok=True)

TARGET_LABEL = "punto_braille"
POINT_RADIUS = 8
MASK_VALUE = 255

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

def make_overlay(image, mask):
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    overlay = image.copy()
    overlay[mask > 0] = (0, 0, 255)
    blended = cv2.addWeighted(image, 0.75, overlay, 0.25, 0)
    return blended

def resolve_image_path(stem, image_path_from_json=None):
    if image_path_from_json:
        candidate = os.path.join(IMG_DIR, os.path.basename(image_path_from_json))
        if os.path.exists(candidate):
            return candidate

    for ext in VALID_IMAGE_EXTS:
        candidate = os.path.join(IMG_DIR, stem + ext)
        if os.path.exists(candidate):
            return candidate

    return None

def draw_point(mask, x, y, radius=POINT_RADIUS, value=MASK_VALUE):
    x_i = int(round(x))
    y_i = int(round(y))
    cv2.circle(mask, (x_i, y_i), radius, value, -1)

def draw_shape(mask, shape):
    label = shape.get("label", "")
    if label != TARGET_LABEL:
        return 0

    shape_type = str(shape.get("shape_type", "")).lower()
    pts = shape.get("points", [])

    if not pts:
        return 0

    if shape_type == "point":
        if len(pts[0]) >= 2:
            x, y = pts[0]
            draw_point(mask, x, y)
            return 1
        return 0

    elif shape_type == "circle":
        if len(pts) >= 2:
            x1, y1 = pts[0]
            x2, y2 = pts[1]
            r = int(round(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5))
            r = max(r, 1)
            cv2.circle(mask, (int(round(x1)), int(round(y1))), r, MASK_VALUE, -1)
            return 1
        return 0

    elif shape_type == "rectangle":
        if len(pts) >= 2:
            x1, y1 = pts[0]
            x2, y2 = pts[1]
            x1, x2 = sorted([int(round(x1)), int(round(x2))])
            y1, y2 = sorted([int(round(y1)), int(round(y2))])
            cv2.rectangle(mask, (x1, y1), (x2, y2), MASK_VALUE, -1)
            return 1
        return 0

    elif shape_type == "polygon":
        poly = np.array([[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32)
        if len(poly) >= 3:
            cv2.fillPoly(mask, [poly], MASK_VALUE)
            return 1
        return 0

    return 0

print("BASE_DIR:", BASE_DIR)
print("PROJECT_DIR:", PROJECT_DIR)
print("JSON_DIR:", JSON_DIR)
print("IMG_DIR:", IMG_DIR)
print("OUT_MASK_DIR:", OUT_MASK_DIR)
print("OUT_OV_DIR:", OUT_OV_DIR)
print("TARGET_LABEL:", TARGET_LABEL)
print("POINT_RADIUS:", POINT_RADIUS)

if not os.path.exists(JSON_DIR):
    raise FileNotFoundError(f"No existe la carpeta de labels: {JSON_DIR}")

if not os.path.exists(IMG_DIR):
    raise FileNotFoundError(f"No existe la carpeta de imágenes: {IMG_DIR}")

json_files = sorted([f for f in os.listdir(JSON_DIR) if f.lower().endswith(".json")])

if len(json_files) == 0:
    print("No se encontraron archivos JSON en labels_anylabeling.")

total_json = 0
total_shapes = 0
total_valid = 0

for filename in json_files:
    json_path = os.path.join(JSON_DIR, filename)

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error leyendo JSON {json_path}: {e}")
        continue

    image_h = data.get("imageHeight", None)
    image_w = data.get("imageWidth", None)
    image_path_json = data.get("imagePath", None)
    shapes = data.get("shapes", [])

    if image_h is None or image_w is None:
        print(f"JSON sin imageHeight/imageWidth: {json_path}")
        continue

    mask = np.zeros((int(image_h), int(image_w)), dtype=np.uint8)

    valid_count = 0
    for shape in shapes:
        total_shapes += 1
        valid_count += draw_shape(mask, shape)

    stem = os.path.splitext(filename)[0]

    mask_path = os.path.join(OUT_MASK_DIR, f"{stem}.png")
    ok_mask = imwrite_unicode(mask_path, mask)
    if not ok_mask:
        print(f"No se pudo guardar máscara: {mask_path}")
        continue

    img_path = resolve_image_path(stem, image_path_json)
    if img_path is not None:
        img = imread_unicode(img_path, cv2.IMREAD_COLOR)
        if img is not None:
            overlay = make_overlay(img, mask)
            ov_path = os.path.join(OUT_OV_DIR, f"{stem}.png")
            ok_ov = imwrite_unicode(ov_path, overlay)
            if not ok_ov:
                print(f"No se pudo guardar overlay: {ov_path}")
        else:
            print(f"No se pudo leer imagen para overlay: {img_path}")
    else:
        print(f"No se encontró imagen asociada para: {stem}")

    total_json += 1
    total_valid += valid_count
    print(f"[OK] {filename} | anotaciones: {len(shapes)} | válidas rasterizadas: {valid_count}")

print("\nProceso terminado.")
print(f"JSON procesados: {total_json}")
print(f"Shapes encontradas: {total_shapes}")
print(f"Shapes rasterizadas: {total_valid}")
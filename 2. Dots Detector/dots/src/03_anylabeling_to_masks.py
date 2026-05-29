import os
import json
import cv2
import numpy as np
from glob import glob

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

TILES_DIR = os.path.join(PROJECT_DIR, "tiles", "images")
LABELS_DIR = os.path.join(PROJECT_DIR, "tiles", "labels_anylabeling")
MASKS_DIR = os.path.join(PROJECT_DIR, "tiles", "masks")
MASKS_PREVIEW_DIR = os.path.join(PROJECT_DIR, "tiles", "masks_preview")

VALID_IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]

CLASS_MAP = {
    "punto_braille": 1,
    "hueco_braille": 2,
}

# Valores 0/127/255 solo para revisión visual (no usar en entrenamiento).
PREVIEW_CLASS_VALUES = {
    0: 0,
    1: 127,
    2: 255,
}

POINT_RADIUS = 4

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
    files = []
    if not os.path.exists(folder):
        return files
    for name in sorted(os.listdir(folder)):
        ext = os.path.splitext(name)[1].lower()
        if ext in VALID_IMAGE_EXTS:
            files.append(os.path.join(folder, name))
    return files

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

def draw_point_shape(mask, shape):
    label = shape.get("label", "").strip()
    shape_type = shape.get("shape_type", "")
    points = shape.get("points", [])

    if label not in CLASS_MAP:
        return

    if shape_type != "point":
        return

    if len(points) < 1:
        return

    class_id = CLASS_MAP[label]
    x, y = points[0]

    cx = int(round(x))
    cy = int(round(y))

    cv2.circle(mask, (cx, cy), POINT_RADIUS, color=class_id, thickness=-1)
    return True

def mask_to_preview(mask):
    preview = np.zeros_like(mask)
    for class_id, value in PREVIEW_CLASS_VALUES.items():
        preview[mask == class_id] = value
    return preview

def main():
    ensure_dir(MASKS_DIR)
    ensure_dir(MASKS_PREVIEW_DIR)

    print("BASE_DIR   :", BASE_DIR)
    print("PROJECT_DIR:", PROJECT_DIR)
    print("TILES_DIR  :", TILES_DIR)
    print("LABELS_DIR :", LABELS_DIR)
    print("MASKS_DIR  :", MASKS_DIR)
    print("MASKS_PREVIEW_DIR:", MASKS_PREVIEW_DIR)

    image_paths = list_image_files(TILES_DIR)
    if len(image_paths) == 0:
        print(f"No hay imágenes en: {TILES_DIR}")
        return

    json_index, duplicates, all_jsons = build_json_index(LABELS_DIR)

    print(f"Imágenes encontradas: {len(image_paths)}")
    print(f"JSON encontrados: {len(all_jsons)}")
    print(f"JSON indexados por stem: {len(json_index)}")

    if duplicates:
        print(f"[WARN] Hay {len(duplicates)} nombres de JSON duplicados. Se usará el primero encontrado.")

    total = 0
    with_json = 0
    without_json = 0
    with_dots = 0
    shapes_drawn = 0
    shapes_skipped = 0
    empty_json_examples = []
    missing_examples = []

    for img_path in image_paths:
        img = imread_unicode(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[WARN] No se pudo leer imagen: {img_path}")
            continue

        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        stem = os.path.splitext(os.path.basename(img_path))[0]
        json_path = json_index.get(stem, None)

        if json_path is not None and os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            shapes = data.get("shapes", [])
            for shape in shapes:
                if draw_point_shape(mask, shape):
                    shapes_drawn += 1
                else:
                    shapes_skipped += 1

            if np.count_nonzero(mask) > 0:
                with_dots += 1
            elif shapes and len(empty_json_examples) < 10:
                empty_json_examples.append(stem)

            with_json += 1
        else:
            without_json += 1
            if len(missing_examples) < 20:
                missing_examples.append(stem)

        out_path = os.path.join(MASKS_DIR, stem + ".png")
        imwrite_unicode(out_path, mask)

        preview_path = os.path.join(MASKS_PREVIEW_DIR, stem + ".png")
        imwrite_unicode(preview_path, mask_to_preview(mask))

        total += 1

    print("\nMáscaras multiclase generadas.")
    print(f"Total imágenes: {total}")
    print(f"Con JSON: {with_json}")
    print(f"Con puntos dibujados: {with_dots}")
    print(f"Sin JSON (máscara vacía): {without_json}")
    print(f"Formas dibujadas / omitidas: {shapes_drawn} / {shapes_skipped}")
    print(f"Radio usado para cada punto: {POINT_RADIUS}")
    print(
        "\nNota: tiles/masks/ guarda IDs de clase (0=fondo, 1=punto, 2=hueco). "
        "En un visor parecen negras porque 1 y 2 son casi negro en escala 0-255. "
        "Para revisar anotaciones abre tiles/masks_preview/."
    )

    if empty_json_examples:
        print("\n[WARN] JSON con formas pero máscara vacía (revisar etiquetas/tipo):")
        for name in empty_json_examples:
            print(" -", name)

    if missing_examples:
        print("\nEjemplos de imágenes sin JSON asociado:")
        for name in missing_examples:
            print(" -", name)

if __name__ == "__main__":
    main()
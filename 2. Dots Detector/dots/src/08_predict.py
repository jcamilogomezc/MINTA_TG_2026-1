import os
import sys
import argparse
import traceback
import tkinter as tk
from tkinter import filedialog

import cv2
import numpy as np
import pandas as pd
import torch

from utils import (
    ensure_dir,
    imread_unicode,
    imwrite_unicode,
    tile_name_from_coords,
    merge_tiles_average_multiclass,
    make_overlay_multiclass,
    connected_components_to_df_by_class,
)

from model_unet_small import SmallUNet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

MODELS_DIR = os.path.join(PROJECT_DIR, "models")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "inference_runs")
DEFAULT_CHECKPOINT = "braille_unet_best.pt"

TILE_SIZE = 384
STRIDE = 256
MIN_AREA = 5
MAX_AREA = 5000
NUM_CLASSES = 3

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def list_available_runs(models_dir=MODELS_DIR):
    runs = []
    if not os.path.isdir(models_dir):
        return runs

    for name in sorted(os.listdir(models_dir)):
        run_path = os.path.join(models_dir, name)
        best_path = os.path.join(run_path, DEFAULT_CHECKPOINT)
        if os.path.isfile(best_path):
            runs.append((name, best_path))

    legacy = os.path.join(models_dir, DEFAULT_CHECKPOINT)
    if os.path.isfile(legacy):
        runs.append(("(raíz models/)", legacy))

    return runs

def find_latest_model_path(models_dir=MODELS_DIR):
    runs = list_available_runs(models_dir)
    if not runs:
        raise FileNotFoundError(
            f"No hay modelos entrenados en {models_dir}. "
            f"Ejecuta 04_train_unet.py o indica --model."
        )

    return max(runs, key=lambda item: os.path.getmtime(item[1]))[1]

def resolve_model_path(model_arg=None):
    if model_arg is None or str(model_arg).strip() == "":
        return find_latest_model_path()

    model_arg = str(model_arg).strip()
    candidates = [
        model_arg,
        os.path.join(PROJECT_DIR, model_arg),
        os.path.join(MODELS_DIR, model_arg),
        os.path.join(MODELS_DIR, model_arg, DEFAULT_CHECKPOINT),
    ]

    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)

    available = list_available_runs()
    hint = "\n".join(f"  - {name}: {path}" for name, path in available)
    raise FileNotFoundError(
        f"No se encontró el modelo: {model_arg}\n"
        f"Modelos disponibles:\n{hint if hint else '  (ninguno)'}"
    )

def parse_args():
    parser = argparse.ArgumentParser(
        description="Inferencia sobre imágenes completas con U-Net de braille."
    )
    parser.add_argument(
        "-m", "--model",
        default=None,
        help=(
            "Checkpoint .pt, carpeta run_XXX o nombre run_XXX. "
            "Si se omite, usa el run más reciente."
        ),
    )
    return parser.parse_args()

def select_images():
    root = tk.Tk()
    root.withdraw()
    root.update()

    files = filedialog.askopenfilenames(
        title="Selecciona una o varias imágenes",
        filetypes=[
            ("Imágenes", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
            ("Todos los archivos", "*.*")
        ]
    )

    root.destroy()
    return list(files)

def load_model(device, model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No existe el modelo: {model_path}")

    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint.get("config", {})

    use_rgb = bool(config.get("use_rgb", False))
    num_classes = int(config.get("num_classes", NUM_CLASSES))

    model = SmallUNet(
        in_channels=3 if use_rgb else 1,
        out_channels=num_classes
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, use_rgb, num_classes

def normalize_image_for_model(image_bgr, use_rgb=False):
    if use_rgb:
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))
    else:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        image = gray.astype(np.float32) / 255.0
        image = image[None, :, :]
    return image

def pad_image_for_tiling(image, tile_size):
    h, w = image.shape[:2]

    if h < tile_size:
        pad_bottom = tile_size - h
    else:
        remainder_h = h % tile_size
        pad_bottom = 0 if remainder_h == 0 else (tile_size - remainder_h)

    if w < tile_size:
        pad_right = tile_size - w
    else:
        remainder_w = w % tile_size
        pad_right = 0 if remainder_w == 0 else (tile_size - remainder_w)

    if len(image.shape) == 2:
        padded = cv2.copyMakeBorder(image, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT, value=0)
    else:
        padded = cv2.copyMakeBorder(image, 0, pad_bottom, 0, pad_right, cv2.BORDER_CONSTANT, value=(0, 0, 0))

    return padded, h, w

def compute_positions(full_size, tile_size, stride):
    if full_size <= tile_size:
        return [0]

    positions = list(range(0, full_size - tile_size + 1, stride))
    if positions[-1] != full_size - tile_size:
        positions.append(full_size - tile_size)

    return positions

def generate_tiles(image_bgr, page_id, tile_size=TILE_SIZE, stride=STRIDE):
    padded, orig_h, orig_w = pad_image_for_tiling(image_bgr, tile_size)
    H, W = padded.shape[:2]

    ys = compute_positions(H, tile_size, stride)
    xs = compute_positions(W, tile_size, stride)

    tiles = []
    rows = []

    for y0 in ys:
        for x0 in xs:
            tile = padded[y0:y0 + tile_size, x0:x0 + tile_size].copy()
            tile_name = tile_name_from_coords(page_id, x0, y0, ext=".png")

            tiles.append((tile_name, tile))
            rows.append({
                "tile_name": tile_name,
                "page_id": page_id,
                "x0": int(x0),
                "y0": int(y0),
                "tile_size": int(tile_size),
                "page_width": int(orig_w),
                "page_height": int(orig_h)
            })

    index_df = pd.DataFrame(rows)
    return tiles, index_df

def predict_tile_probs(model, tile_bgr, device, use_rgb=False):
    arr = normalize_image_for_model(tile_bgr, use_rgb=use_rgb)
    x = torch.tensor(arr, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

    return probs

def save_tile_predictions(tiles, model, device, pred_probs_dir, use_rgb=False):
    ensure_dir(pred_probs_dir)

    for tile_name, tile_img in tiles:
        probs = predict_tile_probs(model, tile_img, device, use_rgb=use_rgb)
        npy_name = os.path.splitext(tile_name)[0] + ".npy"
        out_path = os.path.join(pred_probs_dir, npy_name)
        np.save(out_path, probs)

def draw_points_overlay_multiclass(image_bgr, points_df):
    out = image_bgr.copy()

    if points_df is None or len(points_df) == 0:
        return out

    for _, row in points_df.iterrows():
        x = int(round(row["cx"]))
        y = int(round(row["cy"]))
        class_id = int(row["class_id"])

        if class_id == 1:
            color = (0, 255, 0)
        elif class_id == 2:
            color = (255, 255, 0)
        else:
            color = (255, 255, 255)

        cv2.circle(out, (x, y), 3, color, -1)

    return out

def process_one_image(image_path, model, device, use_rgb_model=False, num_classes=3):
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    run_dir = os.path.join(OUTPUT_DIR, image_name)

    tiles_dir = os.path.join(run_dir, "tiles")
    pred_probs_dir = os.path.join(run_dir, "pred_probs")
    merged_dir = os.path.join(run_dir, "merged")
    overlays_dir = os.path.join(run_dir, "overlays")
    points_dir = os.path.join(run_dir, "points")

    for d in [run_dir, tiles_dir, pred_probs_dir, merged_dir, overlays_dir, points_dir]:
        ensure_dir(d)

    image = imread_unicode(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"No se pudo leer imagen: {image_path}")

    tiles, index_df = generate_tiles(image_bgr=image, page_id=image_name)

    for tile_name, tile_img in tiles:
        tile_path = os.path.join(tiles_dir, tile_name)
        imwrite_unicode(tile_path, tile_img)

    index_df["tile_path"] = index_df["tile_name"].apply(lambda name: os.path.join(tiles_dir, name))
    index_df.to_csv(os.path.join(run_dir, "tiles_index.csv"), index=False, encoding="utf-8")

    save_tile_predictions(
        tiles=tiles,
        model=model,
        device=device,
        pred_probs_dir=pred_probs_dir,
        use_rgb=use_rgb_model
    )

    avg_probs, pred_mask, used_tiles = merge_tiles_average_multiclass(
        page_group_df=index_df,
        pred_probs_dir=pred_probs_dir,
        num_classes=num_classes
    )

    pred_mask_path = os.path.join(merged_dir, f"{image_name}_pred_mask.png")
    imwrite_unicode(pred_mask_path, pred_mask)

    for class_id in range(num_classes):
        class_prob = avg_probs[class_id]
        class_prob_u8 = np.clip(class_prob * 255.0, 0, 255).astype(np.uint8)
        class_prob_path = os.path.join(merged_dir, f"{image_name}_prob_class_{class_id}.png")
        imwrite_unicode(class_prob_path, class_prob_u8)

    overlay_mask = make_overlay_multiclass(image, pred_mask, alpha=0.30)
    imwrite_unicode(os.path.join(overlays_dir, f"{image_name}_overlay_mask.png"), overlay_mask)

    points_1 = connected_components_to_df_by_class(pred_mask, class_id=1, min_area=MIN_AREA, max_area=MAX_AREA)
    points_2 = connected_components_to_df_by_class(pred_mask, class_id=2, min_area=MIN_AREA, max_area=MAX_AREA)

    if len(points_1) == 0 and len(points_2) == 0:
        points_df = pd.DataFrame(columns=[
            "class_id", "class_name", "component_id", "cx", "cy", "area", "x", "y", "w", "h"
        ])
    else:
        points_df = pd.concat([points_1, points_2], ignore_index=True)

    points_csv_path = os.path.join(points_dir, f"{image_name}_points.csv")
    points_df.to_csv(points_csv_path, index=False, encoding="utf-8")

    points_overlay = draw_points_overlay_multiclass(image, points_df)
    imwrite_unicode(os.path.join(overlays_dir, f"{image_name}_overlay_points.png"), points_overlay)

    summary = {
        "image_path": image_path,
        "run_dir": run_dir,
        "used_tiles": int(used_tiles),
        "num_punto_braille": int((points_df["class_id"] == 1).sum()) if len(points_df) else 0,
        "num_hueco_braille": int((points_df["class_id"] == 2).sum()) if len(points_df) else 0,
        "pred_mask_path": pred_mask_path,
        "points_csv_path": points_csv_path
    }

    return summary

def main():
    args = parse_args()
    model_path = resolve_model_path(args.model)

    selected_files = select_images()

    if not selected_files:
        print("No se seleccionaron imágenes.")
        sys.exit(0)

    selected_files = [f for f in selected_files if os.path.splitext(f)[1].lower() in VALID_EXTS]
    if not selected_files:
        print("No se seleccionaron archivos de imagen válidos.")
        sys.exit(0)

    ensure_dir(OUTPUT_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Modelo:", model_path)

    model, use_rgb_model, num_classes = load_model(device, model_path)

    all_summaries = []
    errors = []

    for image_path in selected_files:
        print(f"\nProcesando: {image_path}")
        try:
            summary = process_one_image(
                image_path=image_path,
                model=model,
                device=device,
                use_rgb_model=use_rgb_model,
                num_classes=num_classes
            )
            all_summaries.append(summary)
            print(
                f"OK -> punto_braille: {summary['num_punto_braille']} | "
                f"hueco_braille: {summary['num_hueco_braille']}"
            )
        except Exception as e:
            errors.append((image_path, str(e)))
            print(f"ERROR en: {image_path}")
            traceback.print_exc()

    pd.DataFrame(all_summaries).to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False, encoding="utf-8")

    if errors:
        pd.DataFrame(errors, columns=["image_path", "error"]).to_csv(
            os.path.join(OUTPUT_DIR, "errors.csv"),
            index=False,
            encoding="utf-8"
        )

    print("\nProceso finalizado.")
    print(f"Imágenes OK: {len(all_summaries)}")
    print(f"Errores: {len(errors)}")
    print(f"Resultados en: {OUTPUT_DIR}")

    del model
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    sys.exit(0)

if __name__ == "__main__":
    main()
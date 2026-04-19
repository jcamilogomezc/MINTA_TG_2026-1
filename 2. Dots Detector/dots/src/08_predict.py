import os
import sys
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
    merge_tiles_average,
    probability_to_mask,
    make_overlay,
    connected_components_to_df,
)

from model_unet_small import SmallUNet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

MODEL_PATH = os.path.join(PROJECT_DIR, "models", "braille_unet_best.pt")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "inference_runs")

TILE_SIZE = 384
STRIDE = 256
THRESHOLD = 0.5
MIN_AREA = 5
MAX_AREA = 5000

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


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


def load_model(device):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"No existe el modelo: {MODEL_PATH}")

    checkpoint = torch.load(MODEL_PATH, map_location=device)
    config = checkpoint.get("config", {})

    use_rgb = bool(config.get("use_rgb", False))

    model = SmallUNet(
        in_channels=3 if use_rgb else 1,
        out_channels=1
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, use_rgb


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
        padded = cv2.copyMakeBorder(
            image, 0, pad_bottom, 0, pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=0
        )
    else:
        padded = cv2.copyMakeBorder(
            image, 0, pad_bottom, 0, pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0)
        )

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


def predict_tile(model, tile_bgr, device, use_rgb=False):
    arr = normalize_image_for_model(tile_bgr, use_rgb=use_rgb)
    x = torch.tensor(arr, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()

    return probs


def save_tile_predictions(tiles, model, device, pred_tiles_dir, use_rgb=False):
    ensure_dir(pred_tiles_dir)

    for tile_name, tile_img in tiles:
        prob = predict_tile(model, tile_img, device, use_rgb=use_rgb)
        prob_u8 = np.clip(prob * 255.0, 0, 255).astype(np.uint8)

        pred_path = os.path.join(pred_tiles_dir, tile_name)
        imwrite_unicode(pred_path, prob_u8)


def run_merge(index_df, pred_tiles_dir, output_mask_path, threshold=THRESHOLD):
    avg_mask, used_tiles = merge_tiles_average(index_df, pred_tiles_dir)
    binary_mask = probability_to_mask(avg_mask, threshold=threshold)
    imwrite_unicode(output_mask_path, binary_mask)
    return avg_mask, binary_mask, used_tiles


def draw_points_overlay(image_bgr, points_df, radius=3, color=(0, 255, 0)):
    out = image_bgr.copy()

    if points_df is None or len(points_df) == 0:
        return out

    for _, row in points_df.iterrows():
        x = int(round(row["cx"]))
        y = int(round(row["cy"]))
        cv2.circle(out, (x, y), radius, color, -1)

    return out


def process_one_image(image_path, model, device, use_rgb_model=False):
    image_name = os.path.splitext(os.path.basename(image_path))[0]
    run_dir = os.path.join(OUTPUT_DIR, image_name)

    tiles_dir = os.path.join(run_dir, "tiles")
    pred_tiles_dir = os.path.join(run_dir, "pred_tiles")
    merged_dir = os.path.join(run_dir, "merged")
    overlays_dir = os.path.join(run_dir, "overlays")
    points_dir = os.path.join(run_dir, "points")

    for d in [run_dir, tiles_dir, pred_tiles_dir, merged_dir, overlays_dir, points_dir]:
        ensure_dir(d)

    image = imread_unicode(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"No se pudo leer imagen: {image_path}")

    tiles, index_df = generate_tiles(
        image_bgr=image,
        page_id=image_name,
        tile_size=TILE_SIZE,
        stride=STRIDE
    )

    for tile_name, tile_img in tiles:
        tile_path = os.path.join(tiles_dir, tile_name)
        imwrite_unicode(tile_path, tile_img)

    index_df["tile_path"] = index_df["tile_name"].apply(
        lambda name: os.path.join(tiles_dir, name)
    )

    tiles_index_path = os.path.join(run_dir, "tiles_index.csv")
    index_df.to_csv(tiles_index_path, index=False, encoding="utf-8")

    save_tile_predictions(
        tiles=tiles,
        model=model,
        device=device,
        pred_tiles_dir=pred_tiles_dir,
        use_rgb=use_rgb_model
    )

    merged_mask_path = os.path.join(merged_dir, f"{image_name}_mask.png")
    avg_mask, binary_mask, used_tiles = run_merge(
        index_df=index_df,
        pred_tiles_dir=pred_tiles_dir,
        output_mask_path=merged_mask_path,
        threshold=THRESHOLD
    )

    avg_mask_u8 = np.clip(avg_mask * 255.0, 0, 255).astype(np.uint8)
    avg_mask_path = os.path.join(merged_dir, f"{image_name}_prob.png")
    imwrite_unicode(avg_mask_path, avg_mask_u8)

    mask_overlay = make_overlay(image, binary_mask, color=(0, 0, 255), alpha=0.30)
    mask_overlay_path = os.path.join(overlays_dir, f"{image_name}_overlay_mask.png")
    imwrite_unicode(mask_overlay_path, mask_overlay)

    points_df = connected_components_to_df(
        binary_mask,
        min_area=MIN_AREA,
        max_area=MAX_AREA
    )

    points_csv_path = os.path.join(points_dir, f"{image_name}_points.csv")
    points_df.to_csv(points_csv_path, index=False, encoding="utf-8")

    points_overlay = draw_points_overlay(image, points_df, radius=3, color=(0, 255, 0))
    points_overlay_path = os.path.join(overlays_dir, f"{image_name}_overlay_points.png")
    imwrite_unicode(points_overlay_path, points_overlay)

    summary = {
        "image_path": image_path,
        "run_dir": run_dir,
        "tiles_index_path": tiles_index_path,
        "used_tiles": int(used_tiles),
        "num_points": int(len(points_df)),
        "mask_path": merged_mask_path,
        "prob_path": avg_mask_path,
        "points_csv_path": points_csv_path,
        "overlay_mask_path": mask_overlay_path,
        "overlay_points_path": points_overlay_path
    }

    return summary


def main():
    selected_files = select_images()

    if not selected_files:
        print("No se seleccionaron imágenes.")
        sys.exit(0)

    selected_files = [
        f for f in selected_files
        if os.path.splitext(f)[1].lower() in VALID_EXTS
    ]

    if not selected_files:
        print("No se seleccionaron archivos de imagen válidos.")
        sys.exit(0)

    ensure_dir(OUTPUT_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model, use_rgb_model = load_model(device)

    all_summaries = []
    errors = []

    for image_path in selected_files:
        print(f"\nProcesando: {image_path}")
        try:
            summary = process_one_image(
                image_path=image_path,
                model=model,
                device=device,
                use_rgb_model=use_rgb_model
            )
            all_summaries.append(summary)
            print(f"OK -> puntos detectados: {summary['num_points']}")
        except Exception as e:
            errors.append((image_path, str(e)))
            print(f"ERROR en: {image_path}")
            traceback.print_exc()

    summary_csv = os.path.join(OUTPUT_DIR, "summary.csv")
    pd.DataFrame(all_summaries).to_csv(summary_csv, index=False, encoding="utf-8")

    if errors:
        errors_csv = os.path.join(OUTPUT_DIR, "errors.csv")
        pd.DataFrame(errors, columns=["image_path", "error"]).to_csv(
            errors_csv, index=False, encoding="utf-8"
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